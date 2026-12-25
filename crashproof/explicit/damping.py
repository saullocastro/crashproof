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
body nodes has no effect on the bodies).

Nodes of kinematic ties (:class:`~crashproof.explicit.tied.TiedType2`) and of the elements
:class:`~crashproof.explicit.rbe.RBE2` and :class:`~crashproof.explicit.rbe.RBE3` are damped after
these have moved their forces (``after_kinematics``, called by the solver after ``model.rigid``): the
damping force `-C v` of a main or independent node is part of its equation of motion, with the mass
and inertia that include the shares of the secondary or dependent nodes. The dependent nodes then
follow the damped accelerations. A tied secondary node, the reference node of an RBE3 and the
coupled components of an RBE2 dependent node have no equation of motion of their own: damping them
alone has no effect.
"""
import math
import re

import numpy as np
import torch

INF = math.inf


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
    r"""Common part: node selection, time window, wall interface"""

    def __init__(self, nodes=None, tstart=0., tstop=INF):
        self.nodes = None if nodes is None else np.unique(np.asarray(nodes, np.int64))
        self.tstart, self.tstop = float(tstart), float(tstop)
        self.work = 0.
        self.dt = 0.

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

    @staticmethod
    def _kinematic(s):
        r"""RBE2 and RBE3 elements, then the kinematic ties of the model (the order in which they follow)"""
        from .rbe import RBE2, RBE3
        from .tied import TiedType2
        return [r for r in s.model.rigid if isinstance(r, (RBE2, RBE3))] + \
               [r for r in s.model.rigid if isinstance(r, TiedType2)]

    def _live_masses(self, s):
        r"""Masses, inertias and rotation flags of the nodes of ties and RBE2/RBE3 as they are now (they
        carry the shares of other nodes, change with the offsets and at the release of a tie)"""
        if self.late is None:
            return
        from .rbe import RBE2
        mass, Ir = s.mass.clone(), s.Ir.clone()
        for e in self._kinematic(s):
            if isinstance(e, RBE2):
                mass[e.ind], Ir[e.ind] = e.M, e.I
        i = self.idx
        self.m = torch.where(self.late, mass[i][:, None], self.m)
        self.I = torch.where(self.late, Ir[i][:, None], self.I)
        self.rot = s.rot[i][:, None]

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
        if late:
            self._live_masses(s)
        first = [] if self.late is not None and not late else None
        for k, (acc, vel, mm) in enumerate(((a, s.v, self.m), (wd, s.w, self.I))):
            a0, v = acc[i], vel[i]
            fd = torch.zeros_like(a0)
            if on:
                an = self._formula(k, a0, v)
                if k:
                    an = torch.where(self.rot, an, a0)
                if self.late is not None:
                    an = torch.where(self.late if late else ~self.late, an, a0)
                # a dof with prescribed motion has no damping force: its reaction does not contain one
                an = torch.where(s.presc[i, 3:] if k else s.presc[i, :3], a0, an)
                acc[i] = an
                fd = mm * (an - a0)
            if first is not None:
                first.append(fd)                           # work and memory: with the second part
            elif late:
                self._work(k, self._fd1[k] + self._free_part(s, k, fd), v, self.dt)
            else:
                self._work(k, fd, v, self.dt)
            self._remember(k, a0, late)
        if first is not None:
            self._fd1 = first
        if late and on:
            for r in self._kinematic(s):
                r.follow_acceleration(s, a, wd)

    def _formula(self, k, a0, v):
        raise NotImplementedError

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
        self.work += float((0.5 * (f0 + fd) * v).sum()) * dt
        fds[k] = fd
        self._fd = fds

    def _on(self, s):
        # time at which the accelerations are evaluated: t^{n+1} = s.t + dt
        t = s.t + self.dt
        return self.tstart <= t <= self.tstop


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
    `f_d = m (\tilde a - a)` is added to :attr:`work` with the rule of the external work of the
    solver, `\tfrac12 (f_d^{n} + f_d^{n+1}) \cdot \Delta t\, v^{n+1/2}`.

    References
    ----------
    Altair Engineering, Radioss Reference Guide, ``/DAMP``.

    Altair Engineering, Radioss Theory Manual, "Explicit Scheme Stability" (Rayleigh damping and the
    critical time step).
    https://help.altair.com/hwsolvers/rad/topics/solvers/rad/theory_dynamic_analysis_explicit_scheme_stability_r.htm
    """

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
        dt : float
            Increment of the solver (safety factor applied), in the time unit of the model.

        Returns
        -------
        float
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
        t = s.t + dt
        if not (self.tstart <= t <= self.tstop):
            return dt
        xi = 0.5 * float(np.max(self.alpha)) * dt
        if s.inc > 0:
            xi += min(float(np.max(self.beta)), dt) / dt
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
            if self.late is not None:
                self._live_masses(s)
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
                    bs = torch.clamp(be, max=dt)
                    an = torch.where(pr, a0, (a0 - al * v0 + bs / dt * a0) / (1. + 0.5 * al * dt))
                    vel[i] = vel[i] + dtavg * (an - a0)
                    fd0.append(mm * (an - a0))      # force of time 0 in the work of the first increment
                s.w.mul_(s.rot[:, None])
                fd0[1] = fd0[1] * self.rot
                if self.late is not None:
                    fd0 = [self._free_part(s, k, f) for k, f in enumerate(fd0)]
                self._fd = fd0

    def _formula(self, k, a0, v):
        dt = self.dt
        al, be = (self.al[3:], self.be[3:]) if k else (self.al[:3], self.be[:3])
        bs = torch.clamp(be, max=dt)
        return (a0 - al * v + bs / dt * (a0 - (self.wd_prev if k else self.a_prev))) / (1. + 0.5 * al * dt)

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
        # no increment yet (an acceleration evaluation outside a step, e.g. of an initial state)
        self._damp(s, a, wd, self._on(s) and self.dt > 0)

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
            self._damp(s, a, wd, self._on(s) and self.dt > 0, late=True)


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
    - a)` goes to :attr:`work` as in :class:`RayleighDamping`.

    References
    ----------
    Altair Engineering, Radioss Reference Guide, ``/DYREL``.
    """

    def __init__(self, T, beta=1., nodes=None, tstart=0., tstop=INF):
        super().__init__(nodes, tstart, tstop)
        self.T, self.beta = float(T), float(beta)

    def _formula(self, k, a0, v):
        om = self.beta * self.dt / self.T
        return (1. - om) * a0 - 2. * om / self.dt * v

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
        if not (self._on(s) and self.dt > 0):
            self._fd = [None, None]
            return
        self._damp(s, a, wd, True)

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
        if self.late is not None and self._on(s) and self.dt > 0:
            self._damp(s, a, wd, True, late=True)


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
    :attr:`work` in the increment that starts at `t^n`. A rigid body or an RBE2 whose master or
    independent node is among the nodes starts from rest as a whole, spin included. Dofs with
    prescribed motion keep it.

    References
    ----------
    Altair Engineering, Radioss Reference Guide, ``/KEREL``.
    """

    def __init__(self, nodes=None, tstart=0., tstop=INF):
        super().__init__(nodes, tstart, tstop)
        self.ke_prev = 0.
        self.resets = []
        self._restart = False           # the next increment starts from rest

    def update_acceleration(self, s, a, wd):
        r"""Mark a restart from rest when the kinetic energy of the nodes has decreased

        Parameters
        ----------
        s : CrashSolver
            The solver, with the half-step velocities ``v``, ``w`` of the increment.
        a, wd : (nn, 3) tensors
            Accelerations and angular accelerations. Not used.
        """
        if not (self._on(s) and self.dt > 0):
            return
        i = self.idx
        self._live_masses(s)
        v, w = s.v[i], s.w[i] * self.rot
        ke = float(0.5 * (self.m * v * v).sum() + 0.5 * (self.I * w * w).sum())
        self._restart = ke < self.ke_prev
        if self._restart:
            self.resets.append(s.t + self.dt)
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
        if not self._restart:
            return
        self._restart = False
        half = 0.5 * dt
        on = torch.zeros(s.nn, 1, dtype=torch.bool, device=s.dev)
        on[self.idx] = True
        free, free_r = on & ~s.presc[:, :3], on & ~s.presc[:, 3:]
        # full-step velocities before (the solver has added dtavg a^n) and after the reset
        v1, w1 = s.v - half * s.a, s.w - half * s.wdot * s.rot[:, None]
        v0, w0 = torch.where(free, torch.zeros_like(v1), v1), torch.where(free_r, torch.zeros_like(w1), w1)
        self.work -= self._removed(s, v1, w1, v0, w0)
        s.v[:] = torch.where(free, half * s.a, s.v)
        s.w[:] = torch.where(free_r, half * s.wdot * s.rot[:, None], s.w)
        for r in s.model.rigid:
            if hasattr(r, 'Jp') and bool(on[r.master]):
                r.pi = (half - dtavg) * r.Mc            # the body adds dtavg Mc
        for h in s.model.walls:                         # ghost nodes of pretension sections follow their masters
            if len(getattr(getattr(h, 'cut', None), 'ghosts', ())):
                s.v[h.g] = s.v[h.m] + h.delta_dot[h.sec, None] * h.n[h.sec]
                s.w[h.g] = s.w[h.m]

    @staticmethod
    def _removed(s, v1, w1, v0, w0):
        r"""Kinetic energy of the full-step velocities ``v1``, ``w1`` less that of ``v0``, ``w0`` (nn, 3), with
        the masses that ``ALLKE`` uses"""
        from .rbe import RBE2
        k = s.ke_mask
        d = lambda m, x, y: 0.5 * float((m[k, None] * (x[k] ** 2 - y[k] ** 2)).sum())
        ke = d(s.mass, v1, v0) + d(s.Ir, w1, w0)
        for r in s.model.rigid:
            if isinstance(r, RBE2):
                ke += r._energy(s, v1, w1) - r._energy(s, v0, w0)
            elif hasattr(r, 'Jp'):
                m, h = r.master, 0.5 * r._dt
                V, W = r.V + h * r.A, r.w + h * r.wdot
                # what prescribed components (or a master outside the nodes) keep
                kv = torch.where(v0[m] == 0., torch.zeros_like(V), V)
                kw = torch.where(w0[m] == 0., torch.zeros_like(W), W)
                q = r.R.T @ kw
                ke += r.kinetic_energy() - 0.5 * r.M * float(kv @ kv) - 0.5 * float(q @ (r.Jp * q))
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
