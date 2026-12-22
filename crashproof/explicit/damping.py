r"""
Nodal damping and relaxation (:mod:`crashproof.explicit.damping`)
===============================================================

Three ways of taking energy out of an explicit solution, as the OpenRadioss options of the same
names:

- :class:`RayleighDamping` (``/DAMP``): Rayleigh mass and stiffness damping `C = \alpha M +
  \beta K` on a group of nodes, for a damped dynamic response or a quasi-static preload;
- :class:`DynamicRelaxation` (``/DYREL``): critical-like damping of a period `T` to reach a
  static state;
- :class:`KineticRelaxation` (``/KEREL``): all velocities set to zero at every maximum of the
  kinetic energy.

They act on the accelerations after the nodal forces have been divided by the mass and before
the rigid walls, rigid bodies and prescribed motions, through the interface of the rigid walls
of :class:`~crashproof.explicit.solver.CrashSolver` (``setup(solver)``, ``update_velocity(solver,
dtavg, dt)``, ``update_acceleration(solver, a, wd)``, ``work``): :func:`add_damping` puts them
first in ``model.walls``. Their ``work`` (negative: the energy taken out) enters ``ALLWK`` as in
OpenRadioss, which counts the damping work in the external work, so the energy balance
``ALLKE + ALLIE = ALLWK`` holds with damping. Nodes of rigid bodies are damped as nodes; the
rigid bodies then overwrite their velocities (as OpenRadioss, damping a node group with rigid
body nodes has no effect on the bodies).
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
    \tilde a^{n+1}`. This is the discretisation of OpenRadioss (its damping routine, read to
    confirm the conventions; the limit `\beta^* \le \Delta t` is stated in the Reference Guide);
    The start accelerations `a^0` are damped in the same way, with a zero previous acceleration
    (as the cycle 0 of OpenRadioss), by correcting the first half-step velocity; the undamped
    `a^0` is the previous acceleration of the first increment. For a single dof with stiffness `k` and mass `m` the damping ratio is
    `\zeta = \alpha / (2\omega) + \beta\omega / 2`, `\omega = \sqrt{k/m}`. The work of the damping forces `f_d = m (\tilde a - a)` is added to :attr:`work` with the
    rule of the external work of the solver, `\tfrac12 (f_d^{n} + f_d^{n+1}) \cdot \Delta
    t\, v^{n+1/2}`.
    """

    def __init__(self, nodes=None, alpha=0., beta=0., tstart=0., tstop=INF):
        super().__init__(nodes, tstart, tstop)
        self.alpha = np.broadcast_to(np.asarray(alpha, float), (6,)).copy()
        self.beta = np.broadcast_to(np.asarray(beta, float), (6,)).copy()

    def setup(self, s):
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
        dt : float
            Increment of the solver (safety factor applied).

        Returns
        -------
        float
            `\Delta t (\sqrt{1 + \xi^2} - \xi)`, `\xi = \tfrac12 \alpha_{max} \Delta t +
            \beta^*_{max} / \Delta t` (`\beta^* = \min(\beta, \Delta t)`; the stiffness term from
            the second increment on) while the damping is active, else ``dt``.

        Notes
        -----
        The critical increment of central differences for a mode `\omega` with damping ratio
        `\zeta` is `\Delta t_{cr} = (2/\omega)(\sqrt{1+\zeta^2} - \zeta)` (stability of the
        damped single-dof recurrence). OpenRadioss shortens its increment under ``/DAMP`` by
        this factor with the `\xi` above, found on the runs of ``verif/crash/output/damp_or.py``
        (increments to 7 digits: 0.99393 for `\alpha = 14`/ms, 0.79620 for `\beta = 2\cdot
        10^{-4}` ms, 0.79149 for both, at `\Delta t = 8.70\cdot 10^{-4}` ms; its first
        increment is reduced by the mass term only).
        """
        t = s.t + dt
        if not (self.tstart <= t <= self.tstop):
            return dt
        xi = 0.5 * float(np.max(self.alpha)) * dt
        if s.inc > 0:
            xi += min(float(np.max(self.beta)), dt) / dt
        return dt * (math.sqrt(1. + xi * xi) - xi)

    def update_velocity(self, s, dtavg, dt):
        self.dt = dt
        if s.inc == 0 and self.a_prev is None:
            # damping of the start accelerations (the cycle 0 of OpenRadioss): correct the first
            # half-step velocities v^{1/2} = v^0 + dtavg a^0 of the free dofs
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
                self._fd = fd0

    def update_acceleration(self, s, a, wd):
        if self.a_prev is None:
            self._init_prev(s)
        dt = self.dt
        # no increment yet (an acceleration evaluation outside a step, e.g. of an initial state)
        on = self._on(s) and dt > 0
        i = self.idx
        for k, (acc, vel, prev, al, be, mm, mask) in enumerate((
                (a, s.v, self.a_prev, self.al[:3], self.be[:3], self.m, None),
                (wd, s.w, self.wd_prev, self.al[3:], self.be[3:], self.I, self.rot))):
            a0 = acc[i]
            fd = torch.zeros_like(a0)
            if on:
                bs = torch.clamp(be, max=dt)
                v = vel[i]
                an = (a0 - al * v + bs / dt * (a0 - prev)) / (1. + 0.5 * al * dt)
                if mask is not None:
                    an = torch.where(mask, an, a0)
                acc[i] = an
                fd = mm * (an - a0)
            self._work(k, fd, vel[i], dt)
            prev.copy_(a0)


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
    \omega)\, a\, \Delta t` (OpenRadioss Reference Guide, ``/DYREL``; `\omega = \beta\Delta t/T`
    as in its source); the same for the angular velocities. The work of the forces `m (\tilde a
    - a)` goes to :attr:`work` as in :class:`RayleighDamping`.
    """

    def __init__(self, T, beta=1., nodes=None, tstart=0., tstop=INF):
        super().__init__(nodes, tstart, tstop)
        self.T, self.beta = float(T), float(beta)

    def update_acceleration(self, s, a, wd):
        if not (self._on(s) and self.dt > 0):
            self._fd = [None, None]
            return
        dt = self.dt
        om = self.beta * dt / self.T
        i = self.idx
        for k, (acc, vel, mm, mask) in enumerate(((a, s.v, self.m, None), (wd, s.w, self.I, self.rot))):
            a0 = acc[i]
            v = vel[i]
            an = (1. - om) * a0 - 2. * om / dt * v
            if mask is not None:
                an = torch.where(mask, an, a0)
            acc[i] = an
            self._work(k, mm * (an - a0), v, dt)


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
    are set to zero (OpenRadioss Reference Guide, ``/KEREL``: "set all velocities to 0 each time
    the kinetic energy reaches a maximum"). The kinetic energy removed goes to :attr:`work`.
    Rigid-body velocities are not reset (the bodies keep their own state).
    """

    def __init__(self, nodes=None, tstart=0., tstop=INF):
        super().__init__(nodes, tstart, tstop)
        self.ke_prev = 0.
        self.resets = []

    def update_acceleration(self, s, a, wd):
        if not (self._on(s) and self.dt > 0):
            return
        i = self.idx
        v, w = s.v[i], s.w[i] * self.rot
        ke = float(0.5 * (self.m * v * v).sum() + 0.5 * (self.I * w * w).sum())
        if ke < self.ke_prev:
            s.v[i] = 0.
            s.w[i] = 0.
            self.work -= ke
            self.resets.append(s.t + self.dt)
            self.ke_prev = 0.
        else:
            self.ke_prev = ke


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
    Card (OpenRadioss configuration file of ``/DAMP``): ``alpha beta grnod_ID skew_ID Tstart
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
