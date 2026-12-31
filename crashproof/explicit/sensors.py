r"""
Sensors, activation and stop criteria (:mod:`crashproof.explicit.sensors`)
==========================================================================

Sensors watch a quantity of the solution and switch from inactive to active when a criterion has
held for a time, as the ``/SENSOR`` options of OpenRadioss; their state can switch loads,
prescribed motions and contacts on or off, and stop the run. :class:`StopCriteria` adds the
``/STOP``-like criteria (energy error, smallest increment, sensors) and :class:`ArrestSensor` the
stop-at-arrest rule of a crush study (the impactor velocity along the impact direction reaches
zero, the run continues for a delay).

The objects are driven by :class:`Controls`, which steps a
:class:`~crashproof.explicit.solver.CrashSolver` and calls ``after_step(solver)`` of every item
(sensors, sections, stop criteria, output writers) after each increment, applies the increment
limits of the damping objects (``limit_dt``) and stops when an item asks for it.

Sensor states are evaluated at the end of an increment (time `t^{n}`) and used from the next
increment on: a load switched on by a sensor active at `t^n` acts from the forces of `t^{n+1}`.

**Device-time mode.** The sensors in ``model.monitors`` keep their state on the device and are evaluated there after every increment, in
their order (``update_dev``), so an activation has the time and the increment of the default mode. Loads and prescribed motions read this
state on the device. Contacts and the end of the run are switched by the host, which looks at the state (:class:`DeviceMonitors`):

- a sensor whose criterion does not hold at the time `t` cannot become active before `t + t_{min} + t_{delay}`, a time sensor not before its
  times. The host looks again before that time; with zero ``tmin`` and ``tdelay`` it looks after every increment. A switch is
  therefore never found later than in the default mode;
- the limits ``emax`` and ``dt_min`` of :class:`StopCriteria` are looked at after every increment. Displacements that are not finite are
  found up to :data:`NAN_EVERY` increments later than in the default mode; the time in the reason is the one at which they appeared.

A sensor class of its own needs ``device_hook = True`` and ``update_dev`` (:class:`Sensor`), otherwise the host evaluates it after
every increment, and a load or contact that it switches keeps the model in the default mode.
"""
import math

import numpy as np
import torch

from .device_loads import hostprop, to_device_scalars

INF = math.inf
#: device-time mode: largest number of increments between two looks of the host at displacements that are not finite
NAN_EVERY = 64


def _reached(t0, t):
    r"""Whether the time ``t`` has reached ``t0``, to round-off (numbers or device scalars)"""
    return t0 <= t * (1 + 1e-12) + 1e-300


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


class Sensor:
    r"""Base class: activation after a criterion has held for ``tmin``, delayed by ``tdelay``

    Parameters
    ----------
    tdelay : float
        Delay between the criterion (held for ``tmin``) and the activation. Default 0.
    tmin : float
        Time for which the criterion must hold without interruption. Default 0.
    name : str
        Title.

    Attributes
    ----------
    active : bool
        State.
    t_crit : float
        Time at which the criterion started to hold (``inf`` while it does not).
    t_start : float
        Activation time ``t_crit + tmin + tdelay`` (``inf`` before the criterion holds).
    t_act : float
        Time of the increment at which the sensor became active.

    Notes
    -----
    The rule follows the Radioss Reference Guide (``/SENSOR/VEL``, ``/SENSOR/ENERGY``: ``Tmin``, the
    shortest time that the criterion holds, and ``Tdelay``); it was not compared with runs. The
    criterion time `t_{crit}` is reset when the criterion stops holding before `t_{crit} + t_{min}`;
    the sensor becomes active, and stays active, at the first evaluation with `t \ge t_{crit} +
    t_{min} + t_{delay}`.

    In the device-time mode the state is made of device scalars, which :meth:`update_dev` advances without a branch. Reading an attribute
    gives a number (one synchronisation).
    """

    device_hook = True                                         # its own body says so: not inherited
    active = hostprop('_act', 'State', bool)
    t_crit = hostprop('_tcr', 'Time at which the criterion started to hold (``inf`` while it does not)')
    t_start = hostprop('_tst', 'Activation time ``t_crit + tmin + tdelay`` (``inf`` before the criterion holds)')
    t_act = hostprop('_tac', 'Time of the increment at which the sensor became active')
    inc_act = hostprop('_iac', 'Increment at which the sensor became active in the device-time mode (-1 before)', int)

    @property
    def value(self):
        r"""Quantity that is watched, at the last evaluation

        :meta private:
        """
        v = self.__dict__['_val']
        if isinstance(v, torch.Tensor):
            v = v.tolist()
            v = tuple(v) if isinstance(v, list) else v
        return v

    @value.setter
    def value(self, x):
        self.__dict__['_val'] = x

    # -- device-time mode
    def start_dev(self, s):
        r"""Put the state on the device

        Parameters
        ----------
        s : CrashSolver
            The solver.
        """
        if self.__dict__.setdefault('_iac', -1) == -1 and self.active:           # active since the default mode
            self.__dict__['_iac'] = int(s.inc)
        to_device_scalars(self, ('_tcr', '_tst', '_tac', '_iac'), s)
        self.__dict__['_act'] = torch.tensor(bool(self.active), device=s.dev)
        v = self.value
        n = self._n_values
        v = v if np.size(v) == n else [np.nan] * n
        self.__dict__['_val'] = torch.tensor(v, dtype=s.dtype, device=s.dev).reshape((n,) if n > 1 else ())
        self._ninc = torch.tensor(int(s.inc), device=s.dev)
        self._nold = torch.zeros((), dtype=torch.int64, device=s.dev)          # increments since the last change of the state

    _n_values = 1

    def criterion_dev(self, s):
        r"""Criterion and watched quantity as device scalars

        Parameters
        ----------
        s : CrashSolver
            The solver.

        Returns
        -------
        crit, value : tensors
            Whether the criterion holds, and the value, shape () or (2,).
        """
        raise NotImplementedError

    def update_dev(self, s):
        r"""As :meth:`update`, without synchronisation

        Parameters
        ----------
        s : CrashSolver
            The solver, at the end of an increment.
        """
        D, t, on = self.__dict__, s._t_dev(), self.__dict__['_act']
        crit, value = self.criterion_dev(s)
        inf = torch.full_like(t, INF)
        tc = torch.where(D['_tcr'] + self.tmin > t, torch.where(crit, torch.where(D['_tcr'] == INF, t, D['_tcr']), inf), D['_tcr'])
        ts = torch.where(tc < INF, tc + self.tmin + self.tdelay, D['_tst'])
        D['_tcr'], D['_tst'] = torch.where(on, D['_tcr'], tc), torch.where(on, D['_tst'], ts)
        D['_val'] = torch.where(on, D['_val'], value)
        self._switch_dev(on | _reached(ts, t), t)

    def _switch_dev(self, new, t):
        r"""New state ``new``, with the time and the increment of an activation"""
        D = self.__dict__
        self._ninc.add_(1)
        up = new & ~D['_act']
        self._nold = torch.where(new != D['_act'], torch.zeros_like(self._nold), self._nold + 1)
        D['_tac'], D['_iac'] = torch.where(up, t, D['_tac']), torch.where(up, self._ninc, D['_iac'])
        D['_act'] = new

    def next_switch(self, t, state):
        r"""Time before which the sensor cannot change its state (device-time mode, on the host)

        Parameters
        ----------
        t : float
            The present time.
        state : dict
            ``{id(sensor): (active, t_start)}`` at that time.

        Returns
        -------
        float
            ``inf`` when it no longer changes.
        """
        on, ts = state[id(self)]
        return INF if on else ts if ts < INF else t + self.tmin + self.tdelay

    def __init__(self, tdelay=0., tmin=0., name=''):
        self.tdelay, self.tmin, self.name = float(tdelay), float(tmin), name
        self.active = False
        self.t_crit = INF
        self.t_start = INF
        self.t_act = INF
        self.value = np.nan

    def criterion(self, s):
        r"""True when the criterion holds at the current state of solver ``s``

        Parameters
        ----------
        s : CrashSolver
            The solver.

        Returns
        -------
        bool
            The criterion holds.
        """
        raise NotImplementedError

    def update(self, s):
        r"""Evaluate the sensor at the current state (time ``s.t``); returns :attr:`active`

        Parameters
        ----------
        s : CrashSolver
            The solver.

        Returns
        -------
        bool
            :attr:`active`.
        """
        if self.active:
            return True
        t = s.t
        crit = bool(self.criterion(s))
        if self.t_crit + self.tmin > t:
            if not crit:
                self.t_crit = INF
            elif self.t_crit == INF:
                self.t_crit = t
        if self.t_crit < INF:
            self.t_start = self.t_crit + self.tmin + self.tdelay
        if self.t_start <= t * (1 + 1e-12) + 1e-300:
            self.active = True
            self.t_act = t
        return self.active

    after_step = update

    def __bool__(self):
        return self.active


class TimeSensor(Sensor):
    r"""Active from ``tdelay`` on, inactive again from ``tstop`` (OpenRadioss ``/SENSOR/TIME``)

    Parameters
    ----------
    tdelay : float
        Activation time.
    tstop : float
        Deactivation time. Default never.
    name : str
        Name of the sensor. Default empty.
    """

    def __init__(self, tdelay=0., tstop=INF, name=''):
        super().__init__(tdelay, 0., name)
        self.tstop = float(tstop)

    device_hook = True

    def update_dev(self, s):
        r"""As :meth:`update`, without synchronisation

        Parameters
        ----------
        s : CrashSolver
            The solver, at the end of an increment.
        """
        D, t = self.__dict__, s._t_dev()
        D['_tcr'], D['_tst'] = torch.zeros_like(t), torch.full_like(t, self.tdelay)
        x = t * (1 + 1e-12) + 1e-300
        self._switch_dev((x >= self.tdelay) & (x < self.tstop), t)

    def next_switch(self, t, state):
        r"""The next of the two times"""
        return min([x for x in (self.tdelay, self.tstop) if not _reached(x, t)] or [INF])

    def criterion(self, s):
        return True

    def update(self, s):
        self.t_crit = 0.
        self.t_start = self.tdelay
        on = self.tdelay <= s.t * (1 + 1e-12) + 1e-300 < self.tstop
        if on and not self.active:
            self.t_act = s.t
        self.active = on
        return on

    after_step = update


def _full_velocity(s, nodes, kind='full', dt=None):
    r"""Velocity of ``nodes``; ``dt``: last increment as a device scalar (device-time mode)"""
    v = s.v[nodes]
    if kind == 'full':
        v = v + 0.5 * (s.dt_prev if dt is None else dt) * s.a[nodes]
    return v


class VelocitySensor(Sensor):
    r"""Velocity of a node above a limit (OpenRadioss ``/SENSOR/VEL``)

    Parameters
    ----------
    node : int
        Node (0-based).
    vmax : float
        The criterion holds when ``|v| > vmax`` (or, with ``direction``, the component).
    direction : (3,) array, optional
        Unit vector: watch the component `v \cdot d` instead of the magnitude.
    below : bool
        Criterion ``< vmax`` instead of ``> vmax`` (not an OpenRadioss option; with ``/SENSOR/NOT``
        of a ``/SENSOR/VEL`` the same). Default False.
    velocity : {'full', 'half'}
        Full-step velocity `v^{n-1/2} + \tfrac12 \Delta t\, a^n` (default) or the half-step
        velocity of the solver (units of the model).
    tdelay, tmin : float
        See :class:`Sensor`.
    name : str
        Name of the sensor. Default empty.

    Notes
    -----
    The cut-off frequency of OpenRadioss (``Fcut``, a Butterworth filter of the velocity) is not
    implemented.
    """

    def __init__(self, node, vmax, direction=None, below=False, velocity='full', tdelay=0., tmin=0., name=''):
        super().__init__(tdelay, tmin, name)
        self.node, self.vmax, self.below, self.velocity = int(node), float(vmax), bool(below), velocity
        self.direction = None if direction is None else np.asarray(direction, float) / np.linalg.norm(direction)

    device_hook = True

    def criterion_dev(self, s):
        v = _full_velocity(s, self.node, self.velocity, s._dtp_dev())
        x = torch.sqrt(_dot(v, v)) if self.direction is None else _dot(v, self.direction.tolist())
        return x < self.vmax if self.below else x > self.vmax, x

    def criterion(self, s):
        v = _full_velocity(s, self.node, self.velocity).detach().cpu().numpy()
        self.value = float(v @ self.direction) if self.direction is not None else float(np.linalg.norm(v))
        return self.value < self.vmax if self.below else self.value > self.vmax


class ArrestSensor(Sensor):
    r"""Arrest of an impactor: its velocity along the impact direction reaches zero

    Parameters
    ----------
    node : int
        Node of the impactor (e.g. the main node of its rigid body).
    direction : (3,) array, optional
        Impact direction. Default: the direction of the first non-zero velocity of the node
        (sign included), fixed at that moment.
    tdelay : float
        Run time after the arrest (the stop-at-arrest rule continues 0.5 ms after it).
    velocity : {'full', 'half'}
        Velocity that is watched, as :class:`VelocitySensor` (units of the model).
    vtol : float
        A velocity below ``vtol`` in magnitude counts as zero before the motion started.
        Default 1e-9 (units of the model).
    name : str
        Name of the sensor. Default empty.

    Notes
    -----
    The rule of the crush study of the tube (``bench_crash_energy.py``): with `s_0` the sign of
    the first non-zero velocity component `v_z` of the impactor, the impactor is arrested at the
    first sample after the start of the motion with `v_z s_0 \le 0`, and the run continues for
    0.5 ms after it. Here the component is taken along ``direction`` (the unit vector of the
    first non-zero velocity unless given), so that the rule holds for any impact direction;
    with a velocity along `z` it is the rule of the study. Arrest = activation of the sensor at
    the arrest time + ``tdelay`` (:attr:`t_crit` is the arrest time).
    """

    def __init__(self, node, direction=None, tdelay=0., velocity='full', vtol=1e-9, name=''):
        super().__init__(tdelay, 0., name)
        self.node, self.velocity, self.vtol = int(node), velocity, float(vtol)
        self.direction = None if direction is None else np.asarray(direction, float) / np.linalg.norm(direction)
        self.started = False

    device_hook = True
    started = hostprop('_sta', 'Whether the motion has started', bool)

    @property
    def direction(self):
        r"""Impact direction, (3,) array, ``None`` before the first velocity"""
        d = self.__dict__['_dir']
        if isinstance(d, torch.Tensor):
            d = d.cpu().numpy()
            return d if d.any() else None
        return d

    @direction.setter
    def direction(self, x):
        self.__dict__['_dir'] = x

    def start_dev(self, s):
        r"""Put the state on the device

        Parameters
        ----------
        s : CrashSolver
            The solver.
        """
        super().start_dev(s)
        d = self.direction
        self.__dict__.update(_sta=torch.tensor(bool(self.started), device=s.dev),
                             _dir=torch.tensor([0.] * 3 if d is None else d.tolist(), dtype=s.dtype, device=s.dev))

    def update_dev(self, s):
        r"""As :meth:`update`, without synchronisation

        Parameters
        ----------
        s : CrashSolver
            The solver, at the end of an increment.
        """
        D, t, on = self.__dict__, s._t_dev(), self.__dict__['_act']
        v = _full_velocity(s, self.node, self.velocity, s._dtp_dev())
        n = torch.sqrt(_dot(v, v))
        have = (D['_dir'] != 0.).any()
        moves = have | (n > self.vtol)
        d = torch.where(have, D['_dir'], torch.where(moves, v / n, torch.zeros_like(v)))
        vd = _dot(v, d)
        look = ~on & (D['_tcr'] == INF)                        # before the arrest
        crit = look & D['_sta'] & (vd <= 0.)
        D['_val'] = torch.where(look & moves, vd, D['_val'])
        D['_sta'] = torch.where(look & moves, D['_sta'] | (vd.abs() > self.vtol), D['_sta'])
        D['_dir'] = torch.where(look, d, D['_dir'])
        D['_tcr'] = torch.where(crit, t, D['_tcr'])
        D['_tst'] = torch.where(crit, t + self.tdelay, D['_tst'])
        self._switch_dev(on | _reached(D['_tst'], t), t)

    def criterion(self, s):
        v = _full_velocity(s, self.node, self.velocity).detach().cpu().numpy()
        if self.direction is None:
            n = np.linalg.norm(v)
            if n <= self.vtol:
                return False
            self.direction = v / n
        vd = float(v @ self.direction)
        self.value = vd
        if not self.started:
            self.started = abs(vd) > self.vtol
            return False
        return vd <= 0.

    def update(self, s):
        if self.active:
            return True
        if self.t_crit == INF and self.criterion(s):
            self.t_crit = s.t
            self.t_start = s.t + self.tdelay
        if self.t_start <= s.t * (1 + 1e-12) + 1e-300:
            self.active = True
            self.t_act = s.t
        return self.active

    after_step = update


class DistanceSensor(Sensor):
    r"""Distance between two nodes outside ``[dmin, dmax]`` (OpenRadioss ``/SENSOR/DIST``)

    Parameters
    ----------
    n1, n2 : int
        Nodes.
    dmin, dmax : float
        The criterion holds when the current distance is below ``dmin`` or above ``dmax``.
    tdelay, tmin : float
        See :class:`Sensor`.
    name : str
        Name of the sensor. Default empty.
    """

    def __init__(self, n1, n2, dmin=-INF, dmax=INF, tdelay=0., tmin=0., name=''):
        super().__init__(tdelay, tmin, name)
        self.n1, self.n2, self.dmin, self.dmax = int(n1), int(n2), float(dmin), float(dmax)

    device_hook = True

    def criterion_dev(self, s):
        x1, x2 = (s.X0[n] + s.u[n] for n in (self.n1, self.n2))
        x = torch.linalg.norm(x2 - x1)
        return (x < self.dmin) | (x > self.dmax), x

    def criterion(self, s):
        x1, x2 = (s.X0[n] + s.u[n] for n in (self.n1, self.n2))
        self.value = float(torch.linalg.norm(x2 - x1))
        return self.value < self.dmin or self.value > self.dmax


#: largest number of terms that torch adds with one thread (GRAIN_SIZE of ATen)
_GRAIN = 32768


def fixed_sum(x):
    r"""Sum of a tensor whose rounding does not depend on the number of threads

    Parameters
    ----------
    x : tensor
        Terms.

    Returns
    -------
    0-d tensor
        ``x.sum()``. On the CPU torch divides a sum of more than 32768 terms among its threads, and the last bits hang on their number:
        such a sum is made of parts of a fixed size, added in their order.
    """
    if x.device.type != 'cpu' or x.numel() <= _GRAIN:
        return x.sum()
    return sum(q.sum() for q in x.reshape(-1).split(_GRAIN))


def nodal_kinetic_energy(m, Ir, v, w):
    r"""Kinetic energy of nodes (0-d tensor), with :func:`fixed_sum`

    Parameters
    ----------
    m, Ir : (k, 1) tensor
        Masses and rotary inertias.
    v, w : (k, 3) tensor
        Velocities and angular velocities.
    """
    return 0.5 * fixed_sum(m * v ** 2) + 0.5 * fixed_sum(Ir * w ** 2)


class EnergySensor(Sensor):
    r"""Internal or kinetic energy outside bounds (OpenRadioss ``/SENSOR/ENERGY``)

    Parameters
    ----------
    blocks : list, optional
        Element blocks whose energies are watched (a part); default the whole model
        (``ALLIE``, ``ALLKE``).
    iemin, iemax, kemin, kemax : float
        The criterion holds when IE < iemin, IE > iemax, KE < kemin or KE > kemax (the first
        that applies, in this order, as OpenRadioss).
    tdelay, tmin : float
        See :class:`Sensor`.
    name : str
        Name of the sensor. Default empty.

    Notes
    -----
    For blocks, IE is the sum of ``block.eint`` and KE the kinetic energy of the nodes of the
    blocks with the full-step velocity and the lumped mass of the nodes (a node shared with
    other blocks counts with its whole mass). The constant-energy criteria of OpenRadioss
    (``IEtol``, ``IEtime``, ...) are not implemented.

    A sensor evaluated by the host adds the energies itself, in one fixed order (:func:`fixed_sum`), so that it switches in the same
    increment with torch or compiled nodal loops, in a batch, and with any number of threads and processes. The ``ALLKE`` that the
    solver reports is added in the order that is cheapest for each of them, and may differ in the last bits.
    """

    def __init__(self, blocks=None, iemin=-INF, iemax=INF, kemin=-INF, kemax=INF, tdelay=0., tmin=0.,
                 name=''):
        super().__init__(tdelay, tmin, name)
        self.blocks = blocks
        self.iemin, self.iemax, self.kemin, self.kemax = float(iemin), float(iemax), float(kemin), float(kemax)
        self._nodes = None

    device_hook = True
    _n_values = 2

    def start_dev(self, s):
        r"""Put the state on the device

        Parameters
        ----------
        s : CrashSolver
            The solver.
        """
        super().start_dev(s)
        if self.blocks is not None:
            self._nodes = torch.unique(torch.cat([b.c.flatten() for b in self.blocks]))

    def criterion_dev(self, s):
        if self.blocks is None:
            E = s._E_dev()
            ie, ke = E['ALLIE'], E['ALLKE']
        else:
            ie, ke = self._block_energies(s, s._dtp_dev())
        ie, ke = ie.to(s.dtype), ke.to(s.dtype)
        return (ie < self.iemin) | (ie > self.iemax) | (ke < self.kemin) | (ke > self.kemax), torch.stack([ie, ke])

    def _block_energies(self, s, dt):
        r"""Internal and kinetic energy of the blocks as tensors, with the last increment ``dt``"""
        nd = self._nodes
        v = _full_velocity(s, nd, dt=dt)
        w = s.w[nd] + 0.5 * dt * s.wdot[nd]
        return sum(fixed_sum(b.eint) for b in self.blocks), \
            0.5 * fixed_sum(s.mass[nd, None] * v * v) + 0.5 * fixed_sum(s.Ir[nd, None] * w * w)

    @staticmethod
    def _model_energies(s):
        r"""``ALLIE`` and ``ALLKE`` of the model of a solver (floats), as :class:`~crashproof.explicit.distributed_hooks.GlobalState` adds them"""
        m, k, h = s.model, torch.nonzero(s.ke_mask).reshape(-1), 0.5 * s.dt_prev
        ke = float(nodal_kinetic_energy(s.mass[k, None], s.Ir[k, None], s.v[k] + h * s.a[k], s.w[k] + h * s.wdot[k]))
        ke += sum(r.kinetic_energy() for r in m.rigid)
        if m.ams is not None:
            ke += m.ams.kinetic_energy_added(s.v + h * s.a)
        return float(sum(fixed_sum(b.eint) for b in m.blocks)), ke

    def energies(self, s):
        r"""(IE, KE) of the watched blocks or of the model

        Parameters
        ----------
        s : CrashSolver
            The solver.

        Returns
        -------
        ie, ke : float
            Internal and kinetic energy, in the energy unit of the model.
        """
        if self.blocks is None:
            whole = getattr(s, 'model_energies', None)         # the model of a decomposed run
            return whole() if whole is not None else self._model_energies(s)
        if self._nodes is None:
            self._nodes = torch.unique(torch.cat([b.c.flatten() for b in self.blocks]))
        ie, ke = self._block_energies(s, s.dt_prev)
        return float(ie), float(ke)

    def criterion(self, s):
        ie, ke = self.energies(s)
        self.value = (ie, ke)
        return ie < self.iemin or ie > self.iemax or ke < self.kemin or ke > self.kemax


class NotSensor(Sensor):
    r"""Active while ``sensor`` is not (OpenRadioss ``/SENSOR/NOT``); evaluate ``sensor`` first

    Parameters
    ----------
    sensor : Sensor
        The negated sensor.
    name : str
        Name of the sensor. Default empty.
    """

    def __init__(self, sensor, name=''):
        super().__init__(0., 0., name)
        self.sensor = sensor

    device_hook = True

    def update_dev(self, s):
        r"""As :meth:`update`, without synchronisation

        Parameters
        ----------
        s : CrashSolver
            The solver, at the end of an increment.
        """
        self._switch_dev(~self.sensor.__dict__['_act'], s._t_dev())

    def next_switch(self, t, state):
        r"""As the negated sensor; at once if that one has changed after the evaluation of this sensor"""
        return t if state[id(self)][0] == state[id(self.sensor)][0] else self.sensor.next_switch(t, state)

    def update(self, s):
        on = not self.sensor.active
        if on and not self.active:
            self.t_act = s.t
        self.active = on
        return on

    after_step = update


class AndSensor(Sensor):
    r"""Active when all ``sensors`` are (OpenRadioss ``/SENSOR/AND``); evaluate them first

    Parameters
    ----------
    *sensors : Sensor
        The combined sensors.
    name : str
        Name of the sensor. Default empty.
    """

    def __init__(self, *sensors, name=''):
        super().__init__(0., 0., name)
        self.sensors = sensors

    device_hook = True

    def update_dev(self, s):
        r"""As :meth:`update`, without synchronisation

        Parameters
        ----------
        s : CrashSolver
            The solver, at the end of an increment.
        """
        x = torch.stack([q.__dict__['_act'] for q in self.sensors])
        self._switch_dev(x.any() if isinstance(self, OrSensor) else x.all(), s._t_dev())

    def next_switch(self, t, state):
        r"""The first of the combined sensors that may change; at once if one has changed after the evaluation of this sensor"""
        on = (any if isinstance(self, OrSensor) else all)(state[id(q)][0] for q in self.sensors)
        return t if on != state[id(self)][0] else min(q.next_switch(t, state) for q in self.sensors)

    def update(self, s):
        on = all(x.active for x in self.sensors)
        if on and not self.active:
            self.t_act = s.t
        self.active = on
        return on

    after_step = update


class OrSensor(AndSensor):
    r"""Active when one of ``sensors`` is (OpenRadioss ``/SENSOR/OR``); evaluate them first

    Parameters
    ----------
    *sensors : Sensor
        The combined sensors.
    name : str
        Name of the sensor. Default empty.
    """

    device_hook = True

    def update(self, s):
        on = any(x.active for x in self.sensors)
        if on and not self.active:
            self.t_act = s.t
        self.active = on
        return on

    after_step = update


# ------------------------------------------------------------------------------------------------
class SensorAmplitude:
    r"""Amplitude switched by a sensor (loads and prescribed motions, ``sens_ID`` of OpenRadioss)

    Parameters
    ----------
    amplitude : callable
        Time function (e.g. :class:`crashproof.explicit.model.Amplitude`).
    sensor : Sensor
        Switch.
    shift : bool
        Evaluate ``amplitude`` at the time since activation (``t - t_act``), as OpenRadioss
        shifts the functions of loads and imposed velocities by the activation time. Default
        True.
    off_value : float
        Value while the sensor is inactive. Default 0.

    Notes
    -----
    Use it in place of the amplitude of a :class:`~crashproof.explicit.model.Load` or of a
    ``'velocity'`` / ``'displacement'`` :class:`~crashproof.explicit.model.Prescribed`.
    A prescribed displacement switched on later starts from the current displacement only if
    its amplitude is 0 at the activation.

    In the device-time mode the state of the sensor is read on the device, so the switch needs no look of the host
    (:class:`~crashproof.explicit.device_loads.AmplitudeTable`). The sensor must be in ``model.monitors``.
    """

    device_hook = True

    def __init__(self, amplitude, sensor, shift=True, off_value=0.):
        self.amplitude, self.sensor, self.shift, self.off_value = amplitude, sensor, shift, float(off_value)

    def __call__(self, t):
        r"""Value of the amplitude at time ``t``: ``off_value`` until the sensor is active

        Parameters
        ----------
        t : float
            Time, in the time unit of the model.

        Returns
        -------
        float
            The amplitude, at the time since the activation when ``shift`` is set.
        """
        if not self.sensor.active:
            return self.off_value
        return self.amplitude(t - self.sensor.t_act if self.shift else t)


class GatedContact:
    r"""Contact interface acting only while a sensor is active (or inactive)

    Parameters
    ----------
    contact : object
        Interface with ``setup``, ``forces``, ``energy`` (:mod:`crashproof.explicit.contact`).
    sensor : Sensor
        Switch.
    when : bool
        Act while ``sensor.active == when``. Default True (switched on by the sensor).

    Notes
    -----
    While off, ``forces`` is not called (the interface keeps its state, e.g. friction history,
    from its last active increment). Other attributes are read from and written to ``contact``.

    The switch acts on the host, in the device-time mode too: there :class:`DeviceMonitors` tells the host when the sensor has changed, and the
    phases of the contact are left out while it is off. The sensor must be in ``model.monitors``.
    """

    def __init__(self, contact, sensor, when=True):
        self.contact, self.sensor, self.when = contact, sensor, bool(when)

    def setup(self, s):
        r"""Set up the wrapped contact

        Parameters
        ----------
        s : CrashSolver
            The solver.
        """
        return self.contact.setup(s)

    def forces(self, s, dt):
        r"""Add the forces of the wrapped contact while the state of the sensor equals ``when``

        Parameters
        ----------
        s : CrashSolver
            The solver.
        dt : float
            Time increment, in the time unit of the model.
        """
        if self.sensor.active == self.when:
            self.contact.forces(s, dt)

    # -- device-time mode: the state of the sensor at the last look of the host
    acts = True

    def set_state(self, active):
        r"""Take the state of the sensor that the host has read

        Parameters
        ----------
        active : bool
            State of the sensor.

        Returns
        -------
        bool
            The contact is switched by it.
        """
        old, self.acts = self.acts, bool(active) == self.when
        return old != self.acts

    @property
    def inc(self):
        r"""Increment counter of the contact, which stands still while it is off"""
        return self.contact.inc

    @inc.setter
    def inc(self, value):
        if self.acts:
            self.contact.inc = value

    def pre_dev(self, s):
        r"""First phase of the contact, while it acts"""
        if self.acts:
            self.contact.pre_dev(s)
        elif not hasattr(self.contact, '_rb_flag'):
            self.contact._rb_flag = torch.zeros((), dtype=torch.bool, device=s.dev)

    def need_rebuild_dev(self, flag=None):
        r"""Whether the contact, while it acts, needs a new search"""
        return self.acts and self.contact.need_rebuild_dev(flag)

    def post_dev(self, s, dt):
        r"""Contact forces, while it acts"""
        if self.acts:
            self.contact.post_dev(s, dt)

    def __getattr__(self, name):
        return getattr(self.__dict__['contact'], name)

    def __setattr__(self, name, value):
        # what a hook, a hand-over or a pretension writes belongs to the contact: a copy here would hide its value from then on
        own = name in ('contact', 'sensor', 'when', 'acts') or hasattr(type(self), name)
        object.__setattr__(self if own else self.__dict__['contact'], name, value)


# ------------------------------------------------------------------------------------------------
class StopCriteria:
    r"""Criteria that end the run (OpenRadioss ``/STOP``, ``/STOP/LSENSOR``, ``/DT/.../STOP``)

    Parameters
    ----------
    emax : float, optional
        Largest energy error (see Notes). Default no limit.
    positive_only : bool
        Stop only on a positive error (energy created; OpenRadioss ``NERR_POSIT = 1``).
    dt_min : float, optional
        Stop when the time increment falls below ``dt_min`` (time unit of the model). Default 0: no limit.
    sensors : list of Sensor
        Stop when one of them is active.
    nan_check : bool
        Stop when the displacements are not finite. Default True.

    Attributes
    ----------
    stop : bool
        A criterion was met.
    reason : str
        Which one.
    error : float
        Last energy error.

    Notes
    -----
    Energy error as defined by the OpenRadioss Reference Guide for ``/STOP``:

    .. math::
        e = \frac{E_k + E_i}{E_{k,1} + E_{i,1} + W - W_1} - 1

    with `E_k` the kinetic energy (``ALLKE``, translations and rotations), `E_i` the internal
    energy (here ``ALLIE + ALLCT``: elements incl. hourglass, and contact), `W` the external
    work (``ALLWK``), and the index 1 the values at the start of the run (the first call).

    In the device-time mode the criteria are evaluated on the device and read by the host (:class:`DeviceMonitors`).
    """

    device_hook = True
    error = hostprop('_err', 'Last energy error')

    def __init__(self, emax=INF, positive_only=False, dt_min=0., sensors=(), nan_check=True):
        self.emax, self.positive_only, self.dt_min = float(emax), bool(positive_only), float(dt_min)
        self.sensors, self.nan_check = list(sensors), nan_check
        self.stop, self.reason, self.error = False, '', 0.
        self._E1 = None

    @staticmethod
    def _tot(E):
        return E['ALLKE'] + E['ALLIE'] + E.get('ALLCT', 0.)

    # -- device-time mode
    def start_dev(self, s):
        r"""Put the reference energies and the error on the device

        Parameters
        ----------
        s : CrashSolver
            The solver.
        """
        to_device_scalars(self, ('_err',), s)
        E1 = self._E1
        self._E1 = torch.tensor([math.nan] * 2 if E1 is None else [float(x) for x in E1], dtype=s.dtype, device=s.dev)
        self._has1 = torch.tensor(E1 is not None, device=s.dev)
        self._tnan = torch.tensor(INF, dtype=s.dtype, device=s.dev)

    def update_dev(self, s):
        r"""Evaluate the criteria on the device

        Parameters
        ----------
        s : CrashSolver
            The solver, at the end of an increment.
        """
        D, E, t = self.__dict__, s._E_dev(), s._t_dev()
        tot = E['ALLKE'] + E['ALLIE'] + E['ALLCT']
        self._E1 = torch.where(self._has1, self._E1, torch.stack([tot, E['ALLWK']]))
        self._has1 = torch.ones_like(self._has1)
        den = self._E1[0] + E['ALLWK'] - self._E1[1]
        D['_err'] = torch.where(den != 0., tot / den - 1., torch.zeros_like(tot))
        if self.nan_check:
            self._tnan = torch.where((self._tnan == INF) & ~torch.isfinite(s.u).all(), t, self._tnan)

    def _every(self):
        r"""Largest number of increments between two looks of the host"""
        return 1 if self.emax < INF or self.dt_min > 0. else NAN_EVERY if self.nan_check else INF

    def _judge(self, t, dt, err, tnan, on):
        r"""Set :attr:`stop` from the values that the host has read (``on``: states of the sensors)"""
        if (err if self.positive_only else abs(err)) > self.emax:
            self.stop, self.reason = True, 'energy error %.3g > %g at t = %g' % (err, self.emax, t)
        elif dt < self.dt_min:
            self.stop, self.reason = True, 'increment %.4g < %g at t = %g' % (dt, self.dt_min, t)
        elif any(on):
            x = self.sensors[on.index(True)]
            self.stop, self.reason = True, 'sensor %s active at t = %g' % (x.name or type(x).__name__, t)
        elif tnan < INF:
            self.stop, self.reason = True, 'non-finite displacements at t = %g' % tnan

    def start(self, s):
        r"""Take the reference energies (start of the run)

        Parameters
        ----------
        s : CrashSolver
            The solver.
        """
        self._E1 = (self._tot(s.E), s.E['ALLWK'])

    def after_step(self, s):
        r"""Evaluate the criteria and set :attr:`stop` and :attr:`reason` (monitor interface)

        Parameters
        ----------
        s : CrashSolver
            The solver, at the end of an increment.
        """
        if self._E1 is None:
            self.start(s)
        e1, w1 = self._E1
        den = e1 + s.E['ALLWK'] - w1
        self.error = self._tot(s.E) / den - 1. if den != 0 else 0.
        err = self.error if self.positive_only else abs(self.error)
        if err > self.emax:
            self.stop, self.reason = True, 'energy error %.3g > %g at t = %g' % (self.error, self.emax, s.t)
        elif s.inc > 0 and s.dt_prev < self.dt_min:
            self.stop, self.reason = True, 'increment %.4g < %g at t = %g' % (s.dt_prev, self.dt_min, s.t)
        elif any(x.active for x in self.sensors):
            x = [x for x in self.sensors if x.active][0]
            self.stop, self.reason = True, 'sensor %s active at t = %g' % (x.name or type(x).__name__, s.t)
        elif self.nan_check and not bool(torch.isfinite(s.u).all()):
            self.stop, self.reason = True, 'non-finite displacements at t = %g' % s.t
        return self.stop


def _parts(x):
    r"""The sensors that a sensor combines"""
    return [x.sensor] if isinstance(x, NotSensor) else list(x.sensors) if isinstance(x, AndSensor) else []


def monitor_why_not(model):
    r"""Reason why the sensors that switch parts of a model cannot be evaluated on the device

    Parameters
    ----------
    model : CrashModel
        The model.

    Returns
    -------
    str or None
        The reason, ``None`` if they can.
    """
    def check(x, what):
        if not vars(type(x)).get('device_hook', False):
            return '%s is switched by the sensor %s, which has no evaluation on the device' % (what, type(x).__name__)
        if not any(x is q for q in model.monitors):
            return '%s is switched by a sensor (%s) that is not in model.monitors' % (what, x.name or type(x).__name__)
        for q in _parts(x):
            bad = check(q, what)
            if bad:
                return bad
        return None
    for xs, what in ((model.loads, 'a load'), (model.prescribed, 'a prescribed motion'), (model.walls, 'an amplitude of model.walls')):
        for x in xs:
            a = getattr(x, 'amplitude', None)
            bad = check(a.sensor, what) if isinstance(a, SensorAmplitude) else None
            if bad:
                return bad
    for c in model.contacts:
        c = getattr(c, 'x', c)                                 # wrapped for one design of a batch
        if isinstance(c, GatedContact):
            bad = 'a contact is switched by more than one sensor (use AndSensor)' if isinstance(c.contact, GatedContact) else \
                check(c.sensor, 'contact %s' % type(c.contact).__name__)
            if bad:
                return bad
    return None


def check_sensors(model, items=()):
    r"""Refuse a sensor that switches a part of the model and that nobody evaluates

    Parameters
    ----------
    model : CrashModel
        The model, before the first increment.
    items : sequence, optional
        Objects that :class:`Controls` evaluates.

    Raises
    ------
    ValueError
        A sensor of a gated contact, of an amplitude or of the stop criteria (or a part of a combined one) is not in ``model.monitors``
        nor among ``items``, and was not evaluated before. It would keep its first state for the whole run.
    """
    used = []
    for what, xs in (('a load', model.loads), ('a prescribed motion', model.prescribed), ('an amplitude of model.walls', model.walls)):
        used += [(what, x.amplitude.sensor) for x in xs if hasattr(getattr(x, 'amplitude', None), 'sensor')]
    for c in model.contacts:
        c = getattr(c, 'x', c)                                 # wrapped for one design of a batch
        while isinstance(c, GatedContact):
            used.append(('contact %s' % type(c.contact).__name__, c.sensor))
            c = c.contact
    for x in model.monitors:
        if isinstance(x, StopCriteria):
            used += [('the stop criteria', q) for q in x.sensors]
    while used:
        what, x = used.pop()
        if isinstance(x, Sensor):
            if not any(x is q for q in [*model.monitors, *items]) and not x.active and np.isnan(np.asarray(x.value, float)).all():
                raise ValueError('%s: the sensor %s is not in model.monitors, so it is never evaluated' % (what, x.name or type(x).__name__))
            used += [(what, q) for q in _parts(x)]


class DeviceMonitors:
    r"""Sensors and stop criteria of a model in the device-time mode

    Parameters
    ----------
    solver : CrashSolver
        The solver, or the view of a design of a batch.

    Attributes
    ----------
    items : list
        The monitors with a state on the device, in their order; the solver calls ``after_step`` of the others.
    see : int or float
        Number of increments until the next look of the host.

    Notes
    -----
    **Look.** The host reads the time `t`, the time increment `\Delta t`, the states and start times of the sensors that switch a contact or
    stop the run, and the values of the stop criteria. Let `t_b` be the smallest time at which one of these sensors may change
    (:meth:`Sensor.next_switch`). As long as the increment grows by less than a factor `g` (``DT_GROWTH``), the next

    .. math::
        n = \lceil (t_b - t) / (g\,\Delta t) \rceil - 1

    increments end before `t_b`, so the host looks again after `n + 1` increments. A sensor that changed in an earlier increment than
    the last one shows that the increment grew faster: this raises ``RuntimeError``.
    """

    restart_state = False                                      # made again from the monitors

    def __init__(self, solver):
        m = solver.model
        known = {id(x) for x in m.monitors if vars(type(x)).get('device_hook', False)}
        # with a sensor that the host evaluates, a combination or criterion is evaluated by the host too
        whole = lambda x: id(x) in known and all(whole(q) for q in (x.sensors if isinstance(x, StopCriteria) else _parts(x)))
        self.items = [x for x in m.monitors if whole(x)]
        self.gates = [c for c in m.contacts if isinstance(c, GatedContact)]
        for x in self.items:
            x.start_dev(solver)
        self.stops = [x for x in self.items if isinstance(x, StopCriteria)]
        on = {id(x) for x in self.items}
        self.watched = []                                      # sensors whose state the host needs, with those they combine

        def watch(x):
            if id(x) in on and not any(x is q for q in self.watched):
                self.watched.append(x)
                for q in _parts(x):
                    watch(q)
        for x in [c.sensor for c in self.gates] + [q for x in self.stops for q in x.sensors]:
            watch(x)
        self.see, self.last = INF, None
        if self.watched or self.stops:
            self.digest(self.rows(solver).tolist(), first=True)

    def update(self, solver):
        r"""Evaluate all on the device, after an increment

        Parameters
        ----------
        solver : CrashSolver
            The solver.
        """
        for x in self.items:
            x.update_dev(solver)

    def look(self, solver):
        r"""Count an increment and look at the states when it is time to (one synchronisation)

        Parameters
        ----------
        solver : CrashSolver
            The solver.

        Returns
        -------
        bool
            A contact was switched.
        """
        self.see -= 1
        return self.see <= 0 and self.digest(self.rows(solver).tolist())

    def last_look(self, solver):
        r"""Judge the stop criteria at the end of the run, if the host did not look after its last increment

        Parameters
        ----------
        solver : CrashSolver
            The solver.
        """
        if self.stops and self.see < self._see and solver.inc > 0:
            self.digest(self.rows(solver).tolist())

    def rows(self, solver):
        r"""What the host reads in a look, (n,) tensor"""
        num = lambda x: x.to(solver.dtype)
        out = [solver._t_dev(), solver._dtp_dev(), solver._dt_dev()]
        for x in self.watched:
            out += [x.__dict__['_act'], x.__dict__['_tst'], x._nold]
        for x in self.stops:
            out += [x.__dict__['_err'], x._tnan]
        return torch.stack([num(x) for x in out])

    def digest(self, row, first=False):
        r"""Switch the contacts, set ``stop`` of the criteria and the number of increments until the next look

        Parameters
        ----------
        row : list of float
            The numbers of :meth:`rows`.
        first : bool
            At the start of the mode: no criterion is judged.

        Returns
        -------
        bool
            A contact was switched.
        """
        t, dtp, dt = row[:3]
        k = 3 + 3 * len(self.watched)
        state = {id(x): (bool(a), b) for x, a, b in zip(self.watched, row[3:k:3], row[4:k:3])}
        on = lambda x: state[id(x)][0] if id(x) in state else x.active
        if self.last is not None and any(0 < n < self._see - self.see for n in row[5:k:3]):
            raise RuntimeError('device-time mode: a sensor changed before the host looked at it (the time increment grew more than '
                               'DT_GROWTH times between two looks)')
        switched = [c.set_state(on(c.sensor)) for c in self.gates]
        for i, x in enumerate(self.stops):
            if not first:
                x._judge(t, dtp, row[k + 2 * i], row[k + 2 * i + 1], [on(q) for q in x.sensors])
        from .solver import DT_GROWTH
        tb = min([x.next_switch(t, state) for x in self.watched] or [INF])
        n = 0
        if tb == INF:
            n = INF
        elif dt > 0. and math.isfinite(dt):
            n = max(math.ceil((tb - t) / (DT_GROWTH * dt)) - 1, 0)
        self.see = 1 if first else min([n + 1] + [x._every() for x in self.stops])     # first: no sensor was evaluated yet
        self._see, self.last = self.see, state
        return any(switched)


# ------------------------------------------------------------------------------------------------
class Controls:
    r"""Step a solver with sensors, output and stop criteria

    Parameters
    ----------
    solver : CrashSolver
        The solver (created).
    items : sequence
        Objects with ``after_step(solver)``, called in this order after every increment
        (sensors before the objects that read them); an item with a true ``stop`` attribute
        after its call ends the run.

    Notes
    -----
    Increment: ``solver.next_dt()`` (which applies ``limit_dt(solver, dt)`` of the objects of
    ``model.walls`` that have one: mass damping, :mod:`crashproof.explicit.damping`), then
    ``solver.step(dt)``. Items may instead be put in ``model.monitors``, which the solver calls
    after every increment. The items are called once at the start (``after_step`` at the initial
    state), so that sensors on time 0 are set before the first increment.
    """

    def __init__(self, solver, items=()):
        if hasattr(solver, 'dec'):
            raise NotImplementedError('Controls: the items would read one partition of a decomposed run only; put them in '
                                      'model.monitors before the DistributedSolver is created')
        self.s = solver
        self.items = solver._items = list(items)
        self.stop, self.reason = False, ''
        self._started = False

    def next_dt(self):
        r"""Increment of the next step (``solver.next_dt()`` applies the ``limit_dt`` of the
        damping objects itself)"""
        return self.s.next_dt()

    def _call(self):
        for x in self.items:
            x.after_step(self.s)
            if getattr(x, 'stop', False) is True:
                self.stop = True
                self.reason = getattr(x, 'reason', '') or type(x).__name__
                return

    def step(self):
        r"""One increment and the calls of the items; returns False when the run must stop
        (a stop criterion, or the end time ``model.T`` reached)"""
        if not self._started:
            self._started = True
            self._call()
        s = self.s
        if self.stop or s.t >= s.model.T * (1 - 1e-12):
            return False
        s.step(self.next_dt())
        self._call()
        return not self.stop and s.t < s.model.T * (1 - 1e-12)

    def run(self, T=None):
        r"""Step to ``T`` (default ``model.T``) or to a stop; returns the reason (or ``'end'``)

        Parameters
        ----------
        T : float, optional
            End time, in the time unit of the model. Default ``model.T``.

        Returns
        -------
        str
            Reason of the stop, or ``'end'``.

        Raises
        ------
        NotFiniteError
            The energies are not finite at the end (not looked at in the device-time mode, where this would be one more reading).
        """
        s = self.s
        T = s.model.T if T is None else T
        while s.t < T * (1 - 1e-12):
            if not self.step():
                break
        if not self.stop and not s.device_time:
            s._check_end()
        return self.reason if self.stop else 'end'
