"""Sensors, activation and stop criteria (:mod:`crashproof.explicit.sensors`).

Mass-spring and free-mass models with a constant increment, so that the increment at which a
sensor must trigger is known in closed form:

- time sensor: active at the first increment with t >= Tdelay, inactive from Tstop;
- velocity sensor with Tmin and Tdelay: activation at t_crit + Tmin + Tdelay (OpenRadioss rule),
  t_crit reset when the criterion stops holding;
- arrest of an impactor on a spring (velocity zero at t = pi / (2 omega)) and the stop 0.5 time
  units after it (the stop-at-arrest rule of the crush study);
- a load switched on by a sensor (amplitude shifted by the activation time), a gated contact;
- energy-error and increment stop criteria, distance and energy sensors, logic sensors.
"""
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from crashproof.explicit.model import Amplitude, CrashModel, Load, Prescribed  # noqa: E402
from crashproof.explicit.sensors import (AndSensor, ArrestSensor, Controls, DistanceSensor,  # noqa: E402
                                       EnergySensor, GatedContact, NotSensor, OrSensor,
                                       SensorAmplitude, StopCriteria, TimeSensor, VelocitySensor)
from crashproof.explicit.solver import CrashSolver  # noqa: E402
from test_explicit_framework import Spring  # noqa: E402

M, K = 2.0, 50.0
OM = math.sqrt(K / M)
DT = 0.01 / OM


def spring(v0=1.0, k=K, T=10.):
    X0 = np.array([[0., 0., 0.], [1., 0., 0.]])
    v = np.zeros((2, 3))
    v[1, 0] = v0
    return CrashModel(X0=X0, blocks=[Spring([[0, 1]], k, M, DT / 0.9)], v0=v, T=T,
                      prescribed=[Prescribed(nodes=np.array([0]), dofs=(0, 1, 2))])


def test_time_sensor_increment():
    r"""A time sensor is active from the first increment with t >= Tdelay until Tstop.

    With Tdelay = 10.5 and Tstop = 20.2 increments it is active at increments 11 to 20, and the
    activation time is that of increment 11 (1e-15, round-off)."""
    s = CrashSolver(spring(T=30 * DT))
    sen = TimeSensor(tdelay=10.5 * DT, tstop=20.2 * DT)
    on = []
    c = Controls(s, [sen])
    c.step()
    on.append((s.inc, sen.active))
    while c.step():
        on.append((s.inc, sen.active))
    act = [i for i, a in on if a]
    assert act[0] == 11 and act[-1] == 20
    assert abs(sen.t_act - 11 * DT) < 1e-15


def test_velocity_sensor_tmin_tdelay():
    """|v| = v0 |cos(omega t)| < 0.5 v0 from omega t = pi/3; Tmin = 0.2/omega, Tdelay = 0.1/omega"""
    s = CrashSolver(spring(T=3.0 / OM))
    sen = VelocitySensor(1, 0.5, below=True, tmin=0.2 / OM, tdelay=0.1 / OM)
    # a second sensor whose criterion holds only shortly: reset of t_crit
    short = VelocitySensor(1, 0.5, below=True, tmin=2.0 / OM)
    c = Controls(s, [sen, short])
    ts = []
    while c.step():
        ts.append((s.t, float(s.v[1, 0] + 0.5 * s.dt_prev * s.a[1, 0])))
    t = np.array([x[0] for x in ts])
    v = np.array([x[1] for x in ts])
    tc = t[np.argmax(np.abs(v) < 0.5)]                  # first sample with the criterion
    assert abs(sen.t_crit - tc) < 1e-15
    expect = t[np.argmax(t >= tc + 0.3 / OM - 1e-12)]
    assert sen.active and abs(sen.t_act - expect) < 1e-15
    assert abs(tc - (np.pi / 3) / OM) < 2 * DT
    # |v| < 0.5 holds from pi/3 to 2 pi/3 (1.05 / omega) < Tmin: never active, t_crit reset
    assert not short.active and short.t_crit > tc


def test_arrest_and_stop():
    """Impactor (v0 = 1) on a spring: arrest at pi / (2 omega), stop 0.5 / omega later"""
    s = CrashSolver(spring(T=10. / OM))
    arr = ArrestSensor(1, tdelay=0.5 / OM)
    stop = StopCriteria(sensors=[arr])
    c = Controls(s, [arr, stop])
    reason = c.run()
    assert 'sensor' in reason
    assert abs(arr.t_crit - 0.5 * np.pi / OM) < 1.01 * DT
    assert abs(s.t - (arr.t_crit + 0.5 / OM)) < 1.01 * DT
    assert np.allclose(arr.direction, [1, 0, 0])


def test_load_switched_by_sensor():
    """Free mass, load F switched on by a time sensor at Tdelay = 0.3 (increment 0.01)"""
    F = 2.0
    X0 = np.array([[0., 0., 0.], [1., 0., 0.]])
    sen = TimeSensor(tdelay=0.3)
    ld = Load(nodes=np.array([1]), dof=0, value=F, amplitude=SensorAmplitude(Amplitude('const'), sen))
    m = CrashModel(X0=X0, blocks=[Spring([[0, 1]], 0.0, M, 1e-2 / 0.9)], loads=[ld],
                   prescribed=[Prescribed(nodes=np.array([0]), dofs=(0, 1, 2))], T=1.0)
    s = CrashSolver(m)
    c = Controls(s, [sen])
    c.run()
    # the load acts from the forces of the increment after the activation (t_act + dt)
    # (accelerations F/m from t_act + dt on: u = F/(2m) (t - t_act)(t - t_act - dt), exact)
    t1, dt = sen.t_act, s.dt_prev
    u = F * (s.t - t1) * (s.t - t1 - dt) / (2 * M)
    assert abs(float(s.u[1, 0]) - u) < 1e-12
    assert abs(t1 - 0.3) < 1e-12


class _FakeContact:
    def __init__(self):
        self.calls = 0
        self.energy = 0.

    def setup(self, s):
        pass

    def forces(self, s, dt):
        self.calls += 1


def test_gated_contact():
    r"""A contact gated by a time sensor is evaluated only while the sensor is active: Tdelay = 5.5
    increments in a run of 10 gives exactly 4 calls (the sensor turns active at the end of
    increment 6)."""
    sen = TimeSensor(tdelay=5.5 * DT)
    fc = _FakeContact()
    m = spring(T=10 * DT)
    m.contacts.append(GatedContact(fc, sen))
    s = CrashSolver(m)
    Controls(s, [sen]).run()
    assert fc.calls == 4             # increments 7..10 (sensor active at the end of increment 6)
    assert m.contacts[0].energy == 0.


def test_gated_compiled_contact():
    r"""A compiled Type25 obeys its switch, in the default and in the device-time mode

    Impact of ``verif/crash/distributed/check_distributed.py`` over 60 increments. Switched off, no contact force
    acts; always on, the state equals that of the contact without switch bit for bit."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'verif', 'crash', 'distributed'))
    import check_distributed as cd

    def make(switch):
        m = cd._fuse(cd.contact25(), True)
        m.dt_nodal = None
        if switch is not None:
            sen = TimeSensor(1.)                   # not active in this run
            m.monitors = [sen]
            m.contacts = [GatedContact(m.contacts[0], sen, when=switch)]
        return m

    for mode in (False, True):
        peak, u = [], []
        for switch in (True, False, None):
            s = CrashSolver(make(switch), device_time=mode)
            assert s.device_time == mode
            f = 0.
            for _ in range(60):
                s.step()
                f = max(f, float(s.fcont.abs().max()))
            peak.append(f)
            u.append(s.u.clone())
        assert peak[0] == 0. and peak[1] == peak[2] > 0.
        assert torch.equal(u[1], u[2])


def test_stop_energy_error_and_dt():
    r"""Stop criteria: energy error and smallest increment.

    A spring that does not report its internal energy loses half of the balance when the kinetic
    energy is halved, at omega t = pi/4: ``emax = 0.5`` stops the run there, to two increments. With
    the ordinary spring and ``positive_only`` the run reaches its end. A ``dt_min`` above the
    increment stops the run after the first one."""
    class NoEnergy(Spring):           # a spring that does not report its energy: "error"
        def forces(self, s, dt):
            super().forces(s, dt)
            self.eint = torch.zeros_like(self.eint)
    m = spring(T=2.0 / OM)
    m.blocks = [NoEnergy([[0, 1]], K, M, DT / 0.9)]
    s = CrashSolver(m)
    st = StopCriteria(emax=0.5)
    reason = Controls(s, [st]).run()
    assert 'energy error' in reason and st.error < -0.5
    # KE -> spring energy at omega t = pi/4 (KE = 0.5 KE0)
    assert abs(s.t - np.pi / 4 / OM) < 2 * DT
    s = CrashSolver(spring(T=2.0 / OM))
    m = s.model
    st = StopCriteria(emax=0.5, positive_only=True)
    assert Controls(s, [st]).run() == 'end'
    s = CrashSolver(spring(T=2.0 / OM))
    st = StopCriteria(dt_min=2 * DT)
    assert 'increment' in Controls(s, [st]).run() and s.inc == 1


def test_distance_energy_logic():
    r"""Distance, energy and logic sensors on the oscillating mass, against closed forms.

    The distance sensor triggers when the displacement reaches half the amplitude, at omega t =
    pi/6, to one increment. The energy sensors, whose criteria hold from the start, are active
    at t = 0. At the end the NOT of the distance sensor is off and the OR sensor is on."""
    s = CrashSolver(spring(T=1.0 / OM))
    d = DistanceSensor(0, 1, dmax=1.0 + 0.5 / OM)         # amplitude 1/omega
    e = EnergySensor(kemax=0.5 * M * 0.5 ** 2 * 0.999, name='ke')
    eb = EnergySensor(blocks=s.model.blocks, iemin=1e-3)
    n = NotSensor(d)
    a = AndSensor(e, n)
    o = OrSensor(d, eb)
    Controls(s, [d, e, eb, n, a, o]).run()
    # sin(omega t) = 0.5 at omega t = pi/6 (0.52 < 1)
    assert d.active and abs(d.t_act - np.pi / 6 / OM) < 1.01 * DT
    assert e.active and e.t_act == 0.                       # KE0 = 1 > limit
    assert not n.active and o.active
    assert eb.t_act == 0.                                   # IE = 0 < iemin at t = 0


def test_energy_sensor_adds_in_one_order():
    r"""The energies that a sensor compares have the same bits with torch and with compiled nodal loops, in a batch, and with any number of threads"""
    from crashproof.explicit.batch_models import BatchSolver, batch_models
    from crashproof.explicit.fused_shell import fuse_model
    from crashproof.explicit.plane_stress import ElasticPlaneStress
    from crashproof.explicit.rigid import RigidBody
    from crashproof.explicit.sensors import fixed_sum
    from crashproof.explicit.shell4 import Shell4

    def model(n=75, v=1.):                                      # 6 (n + 1)^2 values, about: more than torch adds with one thread
        x, y = np.meshgrid(np.arange(n + 1.), np.arange(2. * n + 1.), indexing='ij')
        X = np.stack((x, y, 0. * x), 2).reshape(-1, 3)
        i, j = np.meshgrid(np.arange(n), np.arange(2 * n), indexing='ij')
        k = (i * (2 * n + 1) + j).ravel()
        b = Shell4(np.stack((k, k + 2 * n + 1, k + 2 * n + 2, k + 1), 1), 1., ElasticPlaneStress(70., .3, 2.7e-6), N=2)
        rng = np.random.default_rng(3)
        m = CrashModel(X, np.ones(len(X), bool), [b], T=1., v0=v * rng.normal(size=X.shape), rigid=[RigidBody(0, np.arange(1, 6))])
        m.monitors = [EnergySensor(kemax=1e9), EnergySensor([b], kemax=1e9)]
        fuse_model(m, strict=True)
        return m

    def run(threads, compiled):
        torch.set_num_threads(threads)
        s = CrashSolver(model())
        s.compiled_step = compiled
        for _ in range(4):
            s.step()
        return [x.value for x in s.model.monitors]
    old = torch.get_num_threads()
    try:
        r = [run(*q) for q in ((1, None), (3, None), (4, None), (1, False), (4, False))]
    finally:
        torch.set_num_threads(old)
    assert all(q == r[0] for q in r) and min(r[0][0]) > 0.

    alone = CrashSolver(model(12))
    batch = BatchSolver(batch_models([model(12), model(12)]))
    for _ in range(4):
        alone.step()
        batch.step()
    for q in batch.views:
        assert [x.value for x in q.model.monitors] == [x.value for x in alone.model.monitors]
    x = torch.rand(10, 3, dtype=torch.float64)
    assert fixed_sum(x) == x.sum()
