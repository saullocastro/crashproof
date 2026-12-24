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
"""
import math

import numpy as np
import torch

INF = math.inf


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
    """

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


def _full_velocity(s, nodes, kind='full'):
    v = s.v[nodes]
    if kind == 'full':
        v = v + 0.5 * s.dt_prev * s.a[nodes]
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

    def criterion(self, s):
        x1, x2 = (s.X0[n] + s.u[n] for n in (self.n1, self.n2))
        self.value = float(torch.linalg.norm(x2 - x1))
        return self.value < self.dmin or self.value > self.dmax


class EnergySensor(Sensor):
    r"""Internal or kinetic energy outside bounds (OpenRadioss ``/SENSOR/ENERGY``)

    Parameters
    ----------
    blocks : list, optional
        Element blocks whose energies are watched (a part); default the whole model
        (``ALLIE``, ``ALLKE`` of the solver).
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
    """

    def __init__(self, blocks=None, iemin=-INF, iemax=INF, kemin=-INF, kemax=INF, tdelay=0., tmin=0.,
                 name=''):
        super().__init__(tdelay, tmin, name)
        self.blocks = blocks
        self.iemin, self.iemax, self.kemin, self.kemax = float(iemin), float(iemax), float(kemin), float(kemax)
        self._nodes = None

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
            return s.E['ALLIE'], s.E['ALLKE']
        if self._nodes is None:
            self._nodes = torch.unique(torch.cat([b.c.flatten() for b in self.blocks]))
        ie = float(sum(b.eint.sum() for b in self.blocks))
        nd = self._nodes
        v = _full_velocity(s, nd)
        w = s.w[nd] + 0.5 * s.dt_prev * s.wdot[nd]
        ke = float(0.5 * (s.mass[nd, None] * v * v).sum() + 0.5 * (s.Ir[nd, None] * w * w).sum())
        return ie, ke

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
    """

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
    from its last active increment). Other attributes are those of ``contact``.

    The switch acts on the host. The device-time mode of the solver calls the phases of a compiled
    contact directly, so :class:`~crashproof.explicit.solver.CrashSolver` refuses that mode for a
    model with a ``GatedContact`` (``device_time=True`` raises ``ValueError``) and keeps the time on
    the host by default. Compiled contacts work inside a ``GatedContact`` there.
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

    def __getattr__(self, name):
        return getattr(self.__dict__['contact'], name)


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
    """

    def __init__(self, emax=INF, positive_only=False, dt_min=0., sensors=(), nan_check=True):
        self.emax, self.positive_only, self.dt_min = float(emax), bool(positive_only), float(dt_min)
        self.sensors, self.nan_check = list(sensors), nan_check
        self.stop, self.reason, self.error = False, '', 0.
        self._E1 = None

    @staticmethod
    def _tot(E):
        return E['ALLKE'] + E['ALLIE'] + E.get('ALLCT', 0.)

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
        self.items = list(items)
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
        """
        s = self.s
        T = s.model.T if T is None else T
        while s.t < T * (1 - 1e-12):
            if not self.step():
                break
        return self.reason if self.stop else 'end'
