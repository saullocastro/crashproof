r"""
Nodal damping and relaxation (:mod:`crashproof.explicit.damping`)
=================================================================

Three ways of taking energy out of an explicit solution, as the OpenRadioss options of the same
names:

- :class:`RayleighDamping` (``/DAMP``): Rayleigh mass and stiffness damping `C = \alpha M +
  \beta K` on a group of nodes, for a damped dynamic response or a quasi-static preload;
- :class:`DynamicRelaxation` (``/DYREL``): critical-like damping of a period `T` to reach a
  static state;
- :class:`KineticRelaxation` (``/KEREL``): all velocities set to zero at every maximum of the
  kinetic energy, from which the solution restarts from rest.

They act on the accelerations after the nodal forces have been divided by the mass and before
the rigid walls, rigid bodies and prescribed motions, through the interface of the rigid walls
of :class:`~crashproof.explicit.solver.CrashSolver` (``setup(solver)``, ``update_velocity(solver,
dtavg, dt)``, ``update_acceleration(solver, a, wd)``, ``work``): :func:`add_damping` puts them
first in ``model.walls``. Their ``work`` (negative: the energy taken out) enters ``ALLWK`` as in
OpenRadioss, which counts the damping work in the external work, so the energy balance
``ALLKE + ALLIE = ALLWK`` holds with damping. A dof with prescribed motion gets no damping force: its
motion is given, and the reaction in ``ALLWK`` does not contain one. Nodes of rigid bodies are damped as nodes; the
rigid bodies then overwrite their velocities (as OpenRadioss, damping a node group with rigid
body nodes has no effect on the bodies). A force that acts on nothing does no work, so these nodes add nothing to ``work``.

With selective mass scaling (:class:`~crashproof.explicit.ams.AMS`) the forces of :class:`RayleighDamping` and
:class:`DynamicRelaxation` are part of its equations, with the coefficients of the lumped mass.

Nodes of kinematic ties (:class:`~crashproof.explicit.tied.TiedType2`) and of the elements
:class:`~crashproof.explicit.rbe.RBE2` and :class:`~crashproof.explicit.rbe.RBE3` are damped after
these have moved their forces (``after_kinematics``, called by the solver after ``model.rigid``): the
damping force `-C v` of a main or independent node is part of its equation of motion, with the mass
and inertia that include the shares of the secondary or dependent nodes. The dependent nodes then
follow the damped accelerations. A tied secondary node, the reference node of an RBE3 and the
coupled components of an RBE2 dependent node have no equation of motion of their own: damping them
alone has no effect.

**Device-time mode.** All three run in the device-time mode of the solver with the operations of the default mode: the time
increment, the work, the time window and, for :class:`KineticRelaxation`, the decision to start from rest are tensors on the
device, and the host reads none of them (:ref:`compiled-device-time`).
"""
import math
import re
import warnings

import numpy as np
import torch

from .device_loads import Derived, hostprop, to_device_scalars

INF = math.inf
#: device-time mode: number of resets of a :class:`KineticRelaxation` whose times are kept between two reads of ``resets``
MAX_RESETS = 65536


def _least(x, dt):
    r"""Tensor ``x`` limited to the increment ``dt``, a number or a device scalar"""
    return torch.minimum(x, dt) if isinstance(dt, torch.Tensor) else torch.clamp(x, max=dt)


def _scaled(s):
    r"""Whether the solver ``s`` solves the equations of selective mass scaling (:class:`~crashproof.explicit.ams.AMS`)"""
    return hasattr(getattr(s.model, 'ams', None), 'impulse')


def add_damping(model, *items):
    r"""Put damping or relaxation objects in front of the rigid walls of a model

    They go after the hooks with ``hook_first`` (pretension sections,
    :mod:`crashproof.explicit.pretension`, and the hand-over hook,
    :mod:`crashproof.explicit.handover`), which move forces between nodes and must act on the
    undamped accelerations.

    Parameters
    ----------
    model : CrashModel
        The model, before its solver is created.
    *items : RayleighDamping, DynamicRelaxation or KineticRelaxation

    Returns
    -------
    list
        ``items``.
    """
    # after the hooks that must see the undamped forces first (pretension sections, hand-over)
    k = 0
    while k < len(model.walls) and getattr(model.walls[k], 'hook_first', False):
        k += 1
    model.walls[k:k] = list(items)
    return list(items)


class _NodalControl:
    r"""Common part: node selection, time window, wall interface

    The methods work with the time increment as a number and, in the device-time mode, as a device scalar. A condition on the
    time is then a tensor, and both of its branches are evaluated."""

    work = hostprop('_wk', 'Work of the damping forces (negative), included in ``ALLWK``')

    def __init__(self, nodes=None, tstart=0., tstop=INF):
        self.nodes = None if nodes is None else np.unique(np.asarray(nodes, np.int64))
        self.tstart, self.tstop = float(tstart), float(tstop)
        self.work = 0.
        self.dt = 0.

    # -- device-time mode
    @property
    def _dev(self):
        r"""``True`` once the device-time mode has started"""
        return isinstance(self.dt, torch.Tensor)

    def start_dev(self, s):
        r"""Prepare the device-time mode: device scalars, forces of the last increment in memory of their own

        Parameters
        ----------
        s : CrashSolver
            The solver.
        """
        to_device_scalars(self, ('_wk', 'dt'), s)
        old = getattr(self, '_fd', None) or [None, None]
        z = lambda: torch.zeros(len(self.idx), 3, dtype=s.dtype, device=s.dev)
        self._fd = {k: z() if old[k] is None else old[k].clone() for k in (0, 1)}
        self._always = self.tstart <= 0. and self.tstop == INF

    def update_velocity_dev(self, s, dtavg, dt):
        r"""As ``update_velocity``, without synchronisation

        Parameters
        ----------
        s : CrashSolver
            The solver.
        dtavg, dt : 0-d tensors
            Averaged increment and increment, in the time unit of the model.
        """
        self.update_velocity(s, dtavg, dt)

    def update_acceleration_dev(self, s, a, wd):
        r"""As ``update_acceleration``, without synchronisation

        Parameters
        ----------
        s : CrashSolver
            The solver.
        a, wd : (nn, 3) tensors
            Accelerations and angular accelerations of all nodes, in the units of the model, changed in place.
        """
        self.update_acceleration(s, a, wd)

    def work_t(self):
        r"""The work as a device scalar (device-time mode)"""
        return self.__dict__['_wk']

    def _add_work(self, x):
        if self._dev:
            self.__dict__['_wk'] = self.__dict__['_wk'] + x
        else:
            self.work += float(x)

    def setup(self, s):
        if self.nodes is None:
            self.idx = torch.arange(s.nn, device=s.dev)
        else:
            self.idx = torch.as_tensor(self.nodes, device=s.dev)
        self.m = s.mass[self.idx][:, None]
        self.I = s.Ir[self.idx][:, None]
        self.rot = s.rot[self.idx][:, None]
        # nodes whose accelerations are set by a tie or an RBE2/RBE3: damped after these
        kin = np.zeros(s.nn, bool)
        for r in self._kinematic(s):
            for n in (r.all_nodes(),) if hasattr(r, 'all_nodes') else (r.secondary, r.main.reshape(-1)):
                kin[n] = True
        late = torch.as_tensor(kin, device=s.dev)[self.idx][:, None]
        self.late = late if bool(late.any()) else None
        self._fd1 = None
        # a rigid body replaces the accelerations of its nodes: a damping force there acts on nothing and does no work
        from .rigid import RigidBody
        body = np.zeros(s.nn, bool)
        for r in s.model.rigid:
            if isinstance(r, RigidBody):
                body[np.r_[int(r.master), np.asarray(r.slaves, np.int64)]] = True
        self.felt = (~torch.as_tensor(body, device=s.dev)[self.idx][:, None]).to(s.dtype)

    @staticmethod
    def _kinematic(s):
        r"""RBE2 and RBE3 elements, then the kinematic ties of the model (the order in which they follow)"""
        from .rbe import RBE2, RBE3
        from .tied import TiedType2
        return [r for r in s.model.rigid if isinstance(r, (RBE2, RBE3))] + \
               [r for r in s.model.rigid if isinstance(r, TiedType2)]

    def _live_masses(self, s):
        r"""Masses, inertias and rotation flags of the nodes as they are now: a moving wall and mass scaling add mass after
        :meth:`setup`, and the nodes of ties and RBE2/RBE3 carry the shares of other nodes, which change with the offsets and
        at the release of a tie"""
        i, mass, Ir = self.idx, s.mass, s.Ir
        if self.late is not None:
            from .rbe import RBE2
            mass, Ir = mass.clone(), Ir.clone()
            for e in self._kinematic(s):
                if isinstance(e, RBE2):
                    mass[e.ind].fill_(e.M)              # no copy from the host, which a CUDA graph refuses
                    Ir[e.ind].fill_(e.I)
            self.rot = s.rot[i][:, None]
        self.m, self.I = mass[i][:, None], Ir[i][:, None]

    def _free_part(self, s, k, fd):
        r"""Damping forces ``fd`` (n, 3) without the components that an RBE2 takes over from its dependent
        nodes (they act on nothing)"""
        from .rbe import RBE2
        for e in self._kinematic(s):
            if isinstance(e, RBE2) and len(e.dep):
                f = torch.zeros(s.nn, 3, dtype=fd.dtype, device=fd.device)
                f[self.idx] = fd
                f[e.s] = f[e.s] - f[e.s] @ (e.Pr if k else e.Pt)
                fd = f[self.idx]
        return fd

    def _damp(self, s, a, wd, on, late=False):
        r"""Damped accelerations (:meth:`_formula`) in place and the work of the damping forces, for the
        nodes outside ties and RBE2/RBE3 or (``late``) for the nodes of these"""
        i = self.idx
        self._live_masses(s)
        first = [] if self.late is not None and not late else None
        for k, (acc, vel, mm) in enumerate(((a, s.v, self.m), (wd, s.w, self.I))):
            if not k and _scaled(s):                       # the translations were damped in the equations of the scaled mass
                continue
            a0, v = acc[i], vel[i]
            fd = torch.zeros_like(a0)
            if on is not False:
                an = self._formula(k, a0, v)
                if on is not True:                         # time window in the device-time mode
                    an = torch.where(on, an, a0)
                if k:
                    an = torch.where(self.rot, an, a0)
                if self.late is not None:
                    an = torch.where(self.late if late else ~self.late, an, a0)
                # a dof with prescribed motion has no damping force: its reaction does not contain one
                an = torch.where(s.presc[i, 3:] if k else s.presc[i, :3], a0, an)
                acc[i] = an
                fd = mm * (an - a0) * self.felt
            if first is not None:
                first.append(fd)                           # work and memory: with the second part
            elif late:
                self._work(k, self._fd1[k] + self._free_part(s, k, fd), v, self.dt)
            else:
                self._work(k, fd, v, self.dt)
            self._remember(k, a0, late)
        if first is not None:
            self._fd1 = first
        if late and on is not False:                       # without effect while the window is closed
            old = None if on is True else (a.clone(), wd.clone())
            for r in self._kinematic(s):
                r.follow_acceleration(s, a, wd)
            if old is not None:                            # time window in the device-time mode: as if not called
                for x, x0 in zip((a, wd), old):
                    x.copy_(torch.where(on, x, x0))

    def _formula(self, k, a0, v):
        raise NotImplementedError

    def scaled_mass_work(self, s, fd, dt):
        r"""Work of the damping forces with selective mass scaling (called by :meth:`crashproof.explicit.ams.AMS.accelerations`)

        Parameters
        ----------
        s : CrashSolver
            The solver.
        fd : (nn, 3) tensor
            Damping forces on all nodes, in the units of the model.
        dt : float
            Increment that ends now, in the time unit of the model.
        """
        self._work(0, fd[self.idx], s.v[self.idx], dt)

    def _at_nodes(self, s, *xs):
        r"""Values (n, 3) at the damped nodes as (nn, 3) tensors"""
        out = []
        for x in xs:
            y = torch.zeros(s.nn, 3, dtype=s.dtype, device=s.dev)
            y[self.idx] = x
            out.append(y)
        return tuple(out)

    def _remember(self, k, a0, late):
        r"""Store what the next increment needs of the undamped accelerations"""

    def update_velocity(self, s, dtavg, dt):
        self.dt = dt

    def _work(self, k, fd, v, dt):
        r"""Work of the damping forces ``fd`` (n, 3) of dof kind ``k`` (0 translations, 1
        rotations) over the increment, trapezoidal in the forces as the external work of the
        solver: `\tfrac12 (f_d^n + f_d^{n+1}) \cdot \Delta t\, v^{n+1/2}`"""
        fds = getattr(self, '_fd', None) or [None, None]
        f0 = fds[k]
        f0 = torch.zeros_like(fd) if f0 is None else f0
        x = (0.5 * (f0 + fd) * v).sum()
        if self._dev:
            self._add_work(self._counted(x * dt))
            fds[k].copy_(fd)
            return
        self.work += float(x) * dt
        fds[k] = fd
        self._fd = fds

    def _counted(self, x):
        r"""Work ``x`` of an increment, or 0 while it does not count (device-time mode)"""
        return x

    def _on(self, s):
        r"""Whether the damping acts: ``bool``, or a device scalar for a time window in the device-time mode"""
        if self._dev:
            if self._always:
                return True
            t = s._t_dev() + self.dt
            return (t >= self.tstart) & (t <= self.tstop)
        # time at which the accelerations are evaluated: t^{n+1} = s.t + dt; no increment yet: an acceleration evaluation
        # outside a step, e.g. of an initial state
        t = s.t + self.dt
        return bool(self.tstart <= t <= self.tstop and self.dt > 0)


class RayleighDamping(_NodalControl):
    r"""Rayleigh mass and stiffness damping of a group of nodes (OpenRadioss ``/DAMP``)

    Parameters
    ----------
    nodes : (n,) int array, optional
        Damped nodes. Default: all.
    alpha : float or (6,) array
        Mass damping coefficient, 1/s (units of the model), for all six dofs or per dof (x, y,
        z, rx, ry, rz, global axes).
    beta : float or (6,) array
        Stiffness damping coefficient, s; limited to the increment (see Notes).
    tstart, tstop : float
        Time window. Default always.

    Attributes
    ----------
    work : float
        Work of the damping forces (negative), included in ``ALLWK``.

    Notes
    -----
    The damping force `-C v` with `C = \alpha M + \beta K` (Rayleigh) is applied per dof with
    the lumped mass and, for the stiffness part, with the rate of the nodal forces in place of
    `K v`:

    .. math::
        \tilde a_i^{n+1} = \frac{a_i^{n+1} - \alpha\, v_i^{n+1/2}
              + \frac{\beta^*}{\Delta t}\,(a_i^{n+1} - a_i^{n})}{1 + \tfrac12\alpha\Delta t},
        \qquad \beta^* = \min(\beta, \Delta t)

    with `a_i = f_i / m_i` the undamped acceleration (`-K v \approx \dot f`, so the stiffness
    term is `-\beta K v / m`), `a^n` the undamped acceleration of the previous increment and
    the mass term implicit in the full-step velocity `v^{n+1} = v^{n+1/2} + \tfrac12 \Delta t\,
    \tilde a^{n+1}`. The Radioss Reference Guide (``/DAMP``) gives the damping `C = \alpha M +
    \beta K` and the limit `\beta^* \le \Delta t`; the discretisation reproduces the OpenRadioss
    runs of ``verif/crash/connectors/tied/or_tied_damp.py``. The start accelerations `a^0` are
    damped in the same way, with a zero previous acceleration (as the cycle 0 of OpenRadioss), by
    correcting the first half-step velocity; the undamped `a^0` is the previous acceleration of the
    first increment. For a single dof with stiffness `k` and mass `m` the damping ratio is `\zeta =
    \alpha / (2\omega) + \beta\omega / 2`, `\omega = \sqrt{k/m}`. The work of the damping forces
    `f_d = m (\tilde a - a)` is added to ``work`` with the rule of the external work of the
    solver, `\tfrac12 (f_d^{n} + f_d^{n+1}) \cdot \Delta t\, v^{n+1/2}`.

    References
    ----------
    Altair Engineering, Radioss Reference Guide, ``/DAMP``.

    Altair Engineering, Radioss Theory Manual, "Explicit Scheme Stability" (Rayleigh damping and the
    critical time step).
    https://help.altair.com/hwsolvers/rad/topics/solvers/rad/theory_dynamic_analysis_explicit_scheme_stability_r.htm
    """

    device_hook = True                                         # device-time mode: hook_why_not
    work = _NodalControl.work                                  # documented attribute of a public class

    def __init__(self, nodes=None, alpha=0., beta=0., tstart=0., tstop=INF):
        super().__init__(nodes, tstart, tstop)
        self.alpha = np.broadcast_to(np.asarray(alpha, float), (6,)).copy()
        self.beta = np.broadcast_to(np.asarray(beta, float), (6,)).copy()

    def setup(self, s):
        r"""Masses and flags of the damped nodes, coefficients on the device of the solver

        Parameters
        ----------
        s : CrashSolver
            The solver.
        """
        super().setup(s)
        tt = lambda x: torch.as_tensor(x, dtype=s.dtype, device=s.dev)
        self.al, self.be = tt(self.alpha), tt(self.beta)
        self.a_prev = None          # undamped accelerations of the previous increment
        self.f_prev = None          # undamped forces (selective mass scaling)

    def _init_prev(self, s):
        # first increment: the start accelerations a^0 (still in the solver at this point)
        self.a_prev = s.a[self.idx].clone()
        self.wd_prev = s.wdot[self.idx].clone()

    def limit_dt(self, s, dt):
        r"""Increment reduced for the damping (hook of ``CrashSolver.next_dt``)

        Parameters
        ----------
        s : CrashSolver
            The solver.
        dt : float or 0-d tensor
            Increment of the solver (safety factor applied), in the time unit of the model.

        Returns
        -------
        float or 0-d tensor
            The reduced increment (see Notes) while the damping is active, else ``dt``.

        Notes
        -----
        The increment is `\Delta t (\sqrt{1 + \xi^2} - \xi)` with `\xi = \tfrac12 \alpha_{max}
        \Delta t + \beta^*_{max} / \Delta t`, `\beta^* = \min(\beta, \Delta t)`; the stiffness
        term acts from the second increment on. The critical increment of central differences for
        a mode `\omega` with damping ratio `\zeta` is `\Delta t_{cr} = (2/\omega)(\sqrt{1+\zeta^2}
        - \zeta)` (stability of the damped single-dof recurrence; Radioss Theory Manual, "Explicit
        Scheme Stability", with `c/m = 2\zeta\omega`). OpenRadioss shortens its increment under
        ``/DAMP`` by this factor with the `\xi` above, found on the runs of
        ``verif/crash/output/damp_or.py`` (increments to 7 digits: 0.99393 for `\alpha = 14`/ms,
        0.79620 for `\beta = 2\cdot 10^{-4}` ms, 0.79149 for both, at `\Delta t = 8.70\cdot
        10^{-4}` ms; its first increment is reduced by the mass term only).
        """
        al, be = float(np.max(self.alpha)), float(np.max(self.beta))
        xi = 0.5 * al * dt
        if isinstance(dt, torch.Tensor):                       # device-time mode
            if s.inc > 0:
                xi = xi + torch.clamp(dt, max=be) / dt
            q = 1. + xi * xi                                   # torch.sqrt on the CPU differs from math.sqrt in the last bit
            d = dt * (torch.pow(q, torch.full_like(q, 0.5)) - xi)
            if self.tstart <= 0. and self.tstop == INF:
                return d
            t = s._t_dev() + dt
            return torch.where((t >= self.tstart) & (t <= self.tstop), d, dt)
        t = s.t + dt
        if not (self.tstart <= t <= self.tstop):
            return dt
        if s.inc > 0:
            xi += min(be, dt) / dt
        return dt * (math.sqrt(1. + xi * xi) - xi)

    def update_velocity(self, s, dtavg, dt):
        r"""Store the increment; in the first one, damp the start accelerations

        The half-step velocities of the first increment are corrected in place.

        Parameters
        ----------
        s : CrashSolver
            The solver.
        dtavg : float
            Increment that multiplied the start accelerations, in the time unit of the model.
        dt : float
            Time increment, in the time unit of the model.
        """
        self.dt = dt
        if s.inc == 0 and self.a_prev is None:
            # damping of the start accelerations (the cycle 0 of OpenRadioss): correct the first
            # half-step velocities v^{1/2} = v^0 + dtavg a^0 of the free dofs
            self._live_masses(s)
            if self.late is not None:
                for e in self._kinematic(s):               # RBE2: its a^0 is that of the whole element
                    if hasattr(e, 'start_velocity') and not e._started:
                        e.start_velocity(s, dtavg)
            self._init_prev(s)
            if self.tstart <= s.t <= self.tstop:
                i = self.idx
                fd0 = []
                for vel, a0, al, be, pr, mm in (
                        (s.v, self.a_prev, self.al[:3], self.be[:3], s.presc[i, :3], self.m),
                        (s.w, self.wd_prev, self.al[3:], self.be[3:], s.presc[i, 3:], self.I)):
                    v0 = vel[i] - dtavg * a0
                    bs = _least(be, dt)
                    if vel is s.v and _scaled(s):       # the forces of time 0 act on the scaled mass
                        self.f_prev = (s.fext + s.fcont - s.fint)[i]
                        a0 = self.f_prev / torch.where(mm > 0., mm, torch.ones_like(mm))
                    an = torch.where(pr, a0, (a0 - al * v0 + bs / dt * a0) / (1. + 0.5 * al * dt))
                    fd0.append(mm * (an - a0))      # force of time 0 in the work of the first increment
                    if vel is s.v and _scaled(s):
                        f0, = self._at_nodes(s, fd0[0])
                        dv = s.model.ams.impulse(s, dtavg * f0)
                        fd0[0] = fd0[0] * ~s.presc[i, :3]
                        s.v = s.v + dv
                    else:
                        vel[i] = vel[i] + dtavg * (an - a0)
                s.w.mul_(s.rot[:, None])
                fd0 = [f * self.felt for f in fd0]
                fd0[1] = fd0[1] * self.rot
                if self.late is not None:
                    fd0 = [self._free_part(s, k, f) for k, f in enumerate(fd0)]
                if self._dev:
                    for k, f in enumerate(fd0):
                        self._fd[k].copy_(f)
                else:
                    self._fd = fd0

    def _formula(self, k, a0, v):
        dt = self.dt
        al, be = (self.al[3:], self.be[3:]) if k else (self.al[:3], self.be[:3])
        bs = _least(be, dt)
        return (a0 - al * v + bs / dt * (a0 - (self.wd_prev if k else self.a_prev))) / (1. + 0.5 * al * dt)

    def scaled_mass_force(self, s, f, dt):
        r"""Damping forces on the lumped mass, for the equations of selective mass scaling

        Parameters
        ----------
        s : CrashSolver
            The solver.
        f : (nn, 3) tensor
            Net nodal forces without damping, in the units of the model.
        dt : float
            Increment that ends now, in the time unit of the model.

        Returns
        -------
        fd, c : (nn, 3) tensors
            Forces, and coefficients of a further force `-\tfrac12 \Delta t\, c\, a` that the equations take implicitly.
        """
        self._live_masses(s)
        i = self.idx
        if self.f_prev is None:
            self.f_prev = f[i].clone()
        z = torch.zeros(len(i), 3, dtype=s.dtype, device=s.dev)
        fd, c = z, z
        if self._on(s):
            c = self.al[:3] * self.m
            fd = -c * s.v[i] + _least(self.be[:3], dt) / dt * (f[i] - self.f_prev)
        self.f_prev = f[i].clone()
        return self._at_nodes(s, fd, c)

    def _remember(self, k, a0, late):
        prev = self.wd_prev if k else self.a_prev
        if self.late is None:
            prev.copy_(a0)
        else:
            prev.copy_(torch.where(self.late if late else ~self.late, a0, prev))

    def update_acceleration(self, s, a, wd):
        r"""Add the damping to the accelerations of the nodes outside ties and RBE2/RBE3

        Parameters
        ----------
        s : CrashSolver
            The solver.
        a, wd : (nn, 3) tensors
            Accelerations and angular accelerations of all nodes, in the units of the model,
            changed in place.
        """
        if self.a_prev is None:
            self._init_prev(s)
        self._damp(s, a, wd, self._on(s))

    def after_kinematics(self, s, a, wd):
        r"""Damping of the nodes of ties and RBE2/RBE3

        Hook of the solver after ``model.rigid``: the accelerations are now those of the constrained
        model.

        Parameters
        ----------
        s : CrashSolver
            The solver.
        a, wd : (nn, 3) tensors
            Accelerations and angular accelerations of all nodes, in the units of the model,
            changed in place.
        """
        if self.late is not None:
            self._damp(s, a, wd, self._on(s), late=True)


class DynamicRelaxation(_NodalControl):
    r"""Dynamic relaxation (OpenRadioss ``/DYREL``)

    Parameters
    ----------
    T : float
        Period to be damped (the period of the lowest mode of interest), in time units.
    beta : float
        Relaxation factor. Default 1.
    nodes : (n,) int array, optional
        Nodes. Default: all.
    tstart, tstop : float
        Time window.

    Notes
    -----
    The accelerations become

    .. math::
        \tilde a = (1 - \omega)\, a - \frac{2\omega}{\Delta t}\, v^{n+1/2}, \qquad
        \omega = \frac{\beta\, \Delta t}{T},

    so that the next half-step velocity is `v^{n+3/2} = (1 - 2\omega)\, v^{n+1/2} + (1 -
    \omega)\, a\, \Delta t` with `\omega = \beta\Delta t/T` (Radioss Reference Guide, ``/DYREL``);
    the same for the angular velocities. The work of the forces `m (\tilde a
    - a)` goes to ``work`` as in :class:`RayleighDamping`.

    References
    ----------
    Altair Engineering, Radioss Reference Guide, ``/DYREL``.
    """

    device_hook = True                                         # device-time mode: hook_why_not

    def __init__(self, T, beta=1., nodes=None, tstart=0., tstop=INF):
        super().__init__(nodes, tstart, tstop)
        self.T, self.beta = float(T), float(beta)

    def _formula(self, k, a0, v):
        om = self.beta * self.dt / self.T
        return (1. - om) * a0 - 2. * om / self.dt * v

    def scaled_mass_force(self, s, f, dt):
        r"""Damping forces on the lumped mass, for the equations of selective mass scaling

        Parameters
        ----------
        s : CrashSolver
            The solver.
        f : (nn, 3) tensor
            Net nodal forces without damping, in the units of the model.
        dt : float
            Increment that ends now, in the time unit of the model.

        Returns
        -------
        fd, c : (nn, 3) tensors
            Forces, and coefficients of a further force `-\tfrac12 \Delta t\, c\, a` that the equations take implicitly.
        """
        self._live_masses(s)
        i = self.idx
        fd = torch.zeros(len(i), 3, dtype=s.dtype, device=s.dev)
        if self._on(s):
            om = self.beta * dt / self.T
            fd = -om * f[i] - 2. * om / dt * self.m * s.v[i]
        return self._at_nodes(s, fd, torch.zeros_like(fd))

    def update_acceleration(self, s, a, wd):
        r"""Relax the accelerations of the nodes outside ties and RBE2/RBE3

        Parameters
        ----------
        s : CrashSolver
            The solver.
        a, wd : (nn, 3) tensors
            Accelerations and angular accelerations of all nodes, in the units of the model,
            changed in place.
        """
        self._acts = on = self._on(s)
        if on is False:
            self._fd = [None, None]
            return
        self._damp(s, a, wd, on)

    def _counted(self, x):
        return x if self._acts is True else torch.where(self._acts, x, torch.zeros_like(x))

    def after_kinematics(self, s, a, wd):
        r"""Relaxation of the nodes of ties and RBE2/RBE3, as :meth:`RayleighDamping.after_kinematics`

        Parameters
        ----------
        s : CrashSolver
            The solver.
        a, wd : (nn, 3) tensors
            Accelerations and angular accelerations of all nodes, in the units of the model,
            changed in place.
        """
        on = self._on(s)
        if self.late is not None and on is not False:
            self._damp(s, a, wd, on, late=True)


class KineticRelaxation(_NodalControl):
    r"""Kinetic energy relaxation (OpenRadioss ``/KEREL``)

    Parameters
    ----------
    nodes : (n,) int array, optional
        Nodes whose kinetic energy is watched and whose velocities are reset. Default: all.
    tstart, tstop : float
        Time window.

    Attributes
    ----------
    resets : list of float
        Times at which the velocities were set to zero.

    Notes
    -----
    At every increment the kinetic energy of the nodes with the half-step velocities,
    `K = \tfrac12 \sum m v^2 + \tfrac12 \sum I_r \omega^2`, is compared with that of the
    previous increment; when it has decreased (a maximum has been passed) all their velocities
    are set to zero (Radioss Reference Guide, ``/KEREL``: "set all velocities to 0 each time
    the kinetic energy reaches a maximum").

    The velocity that is set to zero is the full-step velocity `v^n` of the time `t^n` of the
    positions and forces. The half-step velocity that follows is that of a start from rest,

    .. math::
        v^{n+1/2} = \tfrac12 \Delta t^n\, a^n, \qquad \text{not} \quad \Delta t^n\, a^n ,

    which a zero `v^{n-1/2}` would give. For a linear mode `\omega` and a constant increment
    the first gives `u^{n+k} = u^n \cos k\theta`, `\sin\tfrac12\theta = \tfrac12\omega\Delta t`: the
    displacement never exceeds `u^n` up to the stability limit `\omega\Delta t = 2`. The second
    gives `u^{n+1} = (1 - \omega^2\Delta t^2)\, u^n`, which grows for `\omega\Delta t > \sqrt 2`, so
    the resets would feed energy into the highest modes.

    The kinetic energy at `t^n` that the reset removes, as ``ALLKE`` counts it, goes to
    ``work`` in the increment that starts at `t^n`. A rigid body or an RBE2 whose master or
    independent node is among the nodes starts from rest as a whole, spin included. Dofs with
    prescribed motion keep it.

    References
    ----------
    Altair Engineering, Radioss Reference Guide, ``/KEREL``.
    """

    device_hook = True                                         # device-time mode: hook_why_not

    ke_prev = hostprop('_kep', 'Kinetic energy of the nodes in the last increment, 0 after a reset')
    _restart = hostprop('_rst', 'Whether the next increment starts from rest', bool)

    def __init__(self, nodes=None, tstart=0., tstop=INF):
        super().__init__(nodes, tstart, tstop)
        self.ke_prev = 0.
        self.resets = []
        self._restart = False           # the next increment starts from rest

    @property
    def resets(self):
        r"""Times at which the velocities were set to zero (list of float)

        :meta private:
        """
        n = int(self.__dict__.get('_nres', 0))                 # those of the device-time mode since its start
        if n > MAX_RESETS:
            warnings.warn('KineticRelaxation: only the first %d of %d resets are listed' % (MAX_RESETS, n))
        return self._res + (self._tres[:min(n, MAX_RESETS)].tolist() if n else [])

    @resets.setter
    def resets(self, value):
        self._res = [float(x) for x in value]
        if '_nres' in self.__dict__:
            self._nres.zero_()

    def start_dev(self, s):
        r"""Prepare the device-time mode: device scalars, a list of times, and the bodies and nodes that a reset changes

        Parameters
        ----------
        s : CrashSolver
            The solver.
        """
        old = self.resets
        super().start_dev(s)
        to_device_scalars(self, ('_kep',), s)
        self.__dict__['_rst'] = torch.tensor(bool(self._restart), device=s.dev)
        self._tres = torch.zeros(MAX_RESETS, dtype=s.dtype, device=s.dev)
        self._nres = torch.zeros((), dtype=torch.int64, device=s.dev)
        self.resets = old
        on = self._selected(s)
        self._at = Derived(on=on, k=torch.nonzero(s.ke_mask).reshape(-1), bodies=self._bodies(s, on))

    def _selected(self, s):
        on = torch.zeros(s.nn, 1, dtype=torch.bool, device=s.dev)
        on[self.idx] = True
        return on

    @staticmethod
    def _bodies(s, on):
        r"""The rigid bodies that start from rest with their master"""
        return [r for r in s.model.rigid if hasattr(r, 'Jp') and bool(on[r.master])]

    def update_acceleration(self, s, a, wd):
        r"""Mark a restart from rest when the kinetic energy of the nodes has decreased

        Parameters
        ----------
        s : CrashSolver
            The solver, with the half-step velocities ``v``, ``w`` of the increment.
        a, wd : (nn, 3) tensors
            Accelerations and angular accelerations. Not used.
        """
        on = self._on(s)
        if on is False:
            return
        i, D = self.idx, self.__dict__
        self._live_masses(s)
        v, w = s.v[i], s.w[i] * self.rot
        ke = 0.5 * (self.m * v * v).sum() + 0.5 * (self.I * w * w).sum()
        if self._dev:
            new, zero = ke < D['_kep'], torch.zeros_like(ke)
            if on is not True:
                new, ke = new & on, torch.where(on, ke, D['_kep'])
            D['_rst'], D['_kep'] = new, torch.where(new, zero, ke)
            k = torch.clamp(self._nres, max=MAX_RESETS - 1).reshape(1)
            fits = new & (self._nres < MAX_RESETS)
            self._tres.index_copy_(0, k, torch.where(fits, s._t_dev() + self.dt, self._tres.index_select(0, k)))
            self._nres.add_(new)
            return
        ke = float(ke)
        self._restart = ke < self.ke_prev
        if self._restart:
            self.resets = self.resets + [s.t + self.dt]
            self.ke_prev = 0.
        else:
            self.ke_prev = ke

    def update_velocity(self, s, dtavg, dt):
        r"""Half-step velocities of a start from rest, in the increment after a maximum

        Parameters
        ----------
        s : CrashSolver
            The solver; its velocities ``v``, ``w`` are changed in place.
        dtavg : float
            Mean of this and the previous increment, in the time unit of the model.
        dt : float
            Time increment, in the time unit of the model.
        """
        self.dt = dt
        if self._dev:
            rest = self.__dict__['_rst']                       # device scalar: both cases are evaluated
            self.__dict__['_rst'] = torch.zeros_like(rest)
            on, bodies = self._at.on, self._at.bodies
        else:
            if not self._restart:
                return
            self._restart = False
            rest, on = True, self._selected(s)
            bodies = self._bodies(s, on)
        half = 0.5 * dt
        free, free_r = on & ~s.presc[:, :3], on & ~s.presc[:, 3:]
        # full-step velocities before (the solver has added dtavg a^n) and after the reset
        v1, w1 = s.v - half * s.a, s.w - half * s.wdot * s.rot[:, None]
        v0, w0 = torch.where(free, torch.zeros_like(v1), v1), torch.where(free_r, torch.zeros_like(w1), w1)
        gone = self._removed(s, v1, w1, v0, w0)
        self._add_work(-gone if rest is True else torch.where(rest, -gone, torch.zeros_like(gone)))
        only = lambda x, old: x if rest is True else torch.where(rest, x, old)
        s.v[:] = only(torch.where(free, half * s.a, s.v), s.v)
        s.w[:] = only(torch.where(free_r, half * s.wdot * s.rot[:, None], s.w), s.w)
        for r in bodies:
            r.pi = only((half - dtavg) * r.Mc, r.pi)    # the body adds dtavg Mc
        for h in s.model.walls:                         # ghost nodes of pretension sections follow their masters
            if len(getattr(getattr(h, 'cut', None), 'ghosts', ())):
                s.v[h.g] = only(s.v[h.m] + h.delta_dot[h.sec, None] * h.n[h.sec], s.v[h.g])
                s.w[h.g] = only(s.w[h.m], s.w[h.g])

    def _removed(self, s, v1, w1, v0, w0):
        r"""Kinetic energy of the full-step velocities ``v1``, ``w1`` less that of ``v0``, ``w0`` (nn, 3), with
        the masses that ``ALLKE`` uses; a number, or a device scalar in the device-time mode"""
        from .rbe import RBE2
        k, num = (self._at.k, lambda x: x) if self._dev else (s.ke_mask, float)
        d = lambda m, x, y: 0.5 * num((m[k, None] * (x[k] ** 2 - y[k] ** 2)).sum())
        ke = d(s.mass, v1, v0) + d(s.Ir, w1, w0)
        for r in s.model.rigid:
            if isinstance(r, RBE2):
                ke += r._energy(s, v1, w1, num) - r._energy(s, v0, w0, num)
            elif hasattr(r, 'Jp'):
                m, h = r.master, 0.5 * r._dt
                V, W = r.V + h * r.A, r.w + h * r.wdot
                # what prescribed components (or a master outside the nodes) keep
                kv = torch.where(v0[m] == 0., torch.zeros_like(V), V)
                kw = torch.where(w0[m] == 0., torch.zeros_like(W), W)
                q = r.R.T @ kw
                ke += (r.kinetic_energy_t() if self._dev else r.kinetic_energy()) - 0.5 * r.M * num(kv @ kv) - 0.5 * num(q @ (r.Jp * q))
        if s.model.ams is not None:
            ke += s.model.ams.kinetic_energy_added(v1) - s.model.ams.kinetic_energy_added(v0)
        return ke


# ------------------------------------------------------------------------------------------------
def _f(line, a, b):
    x = line[a:b].strip()
    return float(x.replace('D', 'E').replace('d', 'e')) if x else 0.


def damping_from_radioss(model, strict=True, add=True):
    r"""Rayleigh damping of the ``/DAMP`` cards of a deck read by ``model_from_radioss``

    Parameters
    ----------
    model : CrashModel
        Built by :func:`crashproof.explicit.from_radioss.model_from_radioss`.
    strict : bool
        Raise on a skew (``skew_ID``) or a ``/DAMP`` variant (``/DAMP/VREL``, ``/DAMP/INTER``,
        ``/DAMP/FREQ_RANGE``); otherwise skip the card.
    add : bool
        Put the objects in the model (:func:`add_damping`). Default True.

    Returns
    -------
    dict
        ``{damp_ID: RayleighDamping}``.

    Notes
    -----
    Card (Radioss Reference Guide, ``/DAMP``): ``alpha beta grnod_ID skew_ID Tstart
    Tstop`` (20, 20, 10, 10, 20, 20 characters), then optionally five lines ``alpha beta`` for
    the y, z, xx, yy, zz dofs (the first line then holds x). ``Tstop = 0`` means no end.
    """
    deck = model.radioss.deck
    out = {}
    for u in deck.unknown:
        m = re.match(r'/DAMP(?:/(\d+))?\s*$', u['keyword'].strip())
        if not m:
            if strict and u['keyword'].strip().startswith('/DAMP/') and not \
                    re.match(r'/DAMP/\d+\s*$', u['keyword'].strip()):
                raise NotImplementedError(u['keyword'].strip())
            continue
        did = int(m.group(1) or 0)
        lines = list(u['lines'])
        c = lines[1].ljust(100)
        al, be = _f(c, 0, 20), _f(c, 20, 40)
        grnod = int(_f(c, 40, 50))
        skew = int(_f(c, 50, 60))
        t0, t1 = _f(c, 60, 80), _f(c, 80, 100)
        if skew > 0:
            if strict:
                raise NotImplementedError('/DAMP/%d: skew_ID' % did)
            continue
        alpha, beta = [al] * 6, [be] * 6
        if len(lines) >= 7:
            for k in range(5):
                c = lines[2 + k].ljust(40)
                alpha[k + 1], beta[k + 1] = _f(c, 0, 20), _f(c, 20, 40)
        nodes = deck.node_index(np.asarray(deck.groups['GRNOD'][grnod]['ids'])) if grnod else None
        out[did] = RayleighDamping(nodes, alpha, beta, tstart=t0, tstop=t1 if t1 > 0 else INF)
    if add and out:
        add_damping(model, *out.values())
    return out
