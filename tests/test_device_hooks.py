r"""Damping, shaped rigid walls, pretension of bolts, sensors and stop criteria with the time on the device.

The reference is the default mode of the same model on the same device, for complete runs of the cases of
``verif/crash/fused/check_devhooks.py``. On the CPU all states, energies, activation times and reasons of a stop are equal bit for bit.
On CUDA the default mode divides by the time increment as a number, which torch replaces by a product with its reciprocal, so the two modes
agree to round-off there; a replay from CUDA graphs equals the increments without graphs bit for bit.
"""
import math
import os
import re
import sys
from unittest import mock

import numpy as np
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, 'verif', 'crash', q) for q in ('fused', 'distributed')]

import check_devhooks as ch  # noqa: E402
import check_devloads as cd  # noqa: E402
from test_device_loads import _CpuGraph  # noqa: E402
from crashproof.explicit.agent_output import AgentOutput  # noqa: E402
from crashproof.explicit.batch_models import BatchSolver, why_not  # noqa: E402
from crashproof.explicit.damping import KineticRelaxation, RayleighDamping, add_damping  # noqa: E402
from crashproof.explicit.determinism import set_deterministic  # noqa: E402
from crashproof.explicit.device_loads import FixedSum  # noqa: E402
from crashproof.explicit.model import Amplitude, Load  # noqa: E402
from crashproof.explicit.restart import load_restart, save_restart  # noqa: E402
from crashproof.explicit.sensors import (AndSensor, DistanceSensor, GatedContact, Sensor, StopCriteria,  # noqa: E402
                                         TimeSensor, VelocitySensor)
from crashproof.explicit.solver import CrashSolver  # noqa: E402
from crashproof.results import Run  # noqa: E402

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a GPU')
MODES = ['cpu', pytest.param('cuda', marks=cuda), pytest.param('graph', marks=cuda)]
#: one case of each kind and combination: contact, ties, rigid bodies, nodal time step, element deletion
SOME = ['bt/both', 'rigid/window', 'hex/kerel', 'tube/damped', 'tied/damped', 'bt/cylinder-friction', 'rigid/sphere-moving',
        'hex/parallelogram-tied', 'joint/force', 'joint/adjust', 'joint/damped', 'joint/spring', 'joint/shell', 'bt/velocity', 'hex/logic',
        'bt/logic+motion', 'tied/gatewin', 'tied/gateoff', 'tied/gateboth']


@pytest.fixture(autouse=True)
def torch_step(monkeypatch):
    r"""The device-time mode repeats the torch loops of the default mode bit for bit; the compiled ones (fused_step.py, the default on the CPU)
    add ALLKE and ALLWK in another order: test_fused_step.py"""
    monkeypatch.setattr(CrashSolver, 'compiled_step', False)


@pytest.fixture(autouse=True)
def _deterministic():
    r"""Reproducible sums on CUDA (no effect on the CPU)"""
    prev = set_deterministic(True)
    yield
    set_deterministic(prev)


def _kw(mode):
    return dict(device='cpu' if mode == 'cpu' else 'cuda', device_time=True, cuda_graph=mode == 'graph')


def _equal(x, y, mode):
    r"""Bit for bit on the CPU; on CUDA the motion, the reactions and the energies to 1e-6 of their largest value"""
    assert x.keys() == y.keys()
    if mode == 'cpu':
        assert cd.differ(x, y) == ([], 0.)
        return
    for k in ('u', 'v', 'rf', 'ALLWK', 'ALLIE', 'ALLKE'):
        assert np.abs(x[k] - y[k]).max() <= 1e-6 * np.abs(x[k]).max(), k
    for k in x:
        if k.endswith(('.active', '.stop', '.t_act')):         # also the arrays of the elements and contacts with these names
            p, q = (np.atleast_1d(np.asarray(z[k], float)) for z in (x, y))
            on = np.isfinite(p)
            assert np.array_equal(on, np.isfinite(q)) and (np.abs(p[on] - q[on]) <= 1e-9 * np.abs(p[on])).all(), k


@pytest.mark.parametrize('mode', MODES)
@pytest.mark.parametrize('name', ch.CASES)
def test_equals_default_mode(name, mode):
    r"""Complete run in both modes: the same number of increments and the same state, also of the hooks and sensors"""
    kw = _kw(mode)
    r, x = ch.run(ch.build(name), device=kw['device'], device_time=False)
    s, y = ch.run(ch.build(name), **kw)
    assert s.device_time and not r.device_time and x['inc'] == y['inc'] > 30
    _equal(x, y, mode)


def test_cases_are_not_trivial():
    r"""The hooks act: damping does negative work, kinetic relaxation resets the velocities, every wall is hit, the bolts are locked, and the
    sensors switch inside the run"""
    for name in ('bt/both', 'hex/window', 'tied/dyrelwin', 'tube/kerel'):
        s, x = ch.run(ch.build(name), device_time=True)
        assert s.model.walls[-1].work < -1e-3 * max(x['ALLKE'], x['ALLIE'])
        if 'kerel' in name:
            assert len(s.model.walls[-1].resets) > 5
    for name in (c for c in ch.CASES if '-' in c and c.startswith('bt/')):
        s, x = ch.run(ch.build(name), device_time=True)
        assert np.abs(x['w0.IN']).max() > 1e-3 and x['h0.work'] != 0.
    s, x = ch.run(ch.build('joint/force'), device_time=True)
    for w in s.model.walls:
        assert 0.39 * s.model.T < np.max(w.t_locked) < 0.41 * s.model.T
    for name in ('bt/velocity', 'hex/distance', 'bt/logic+motion', 'tied/gateoff', 'tied/gateon'):
        s, x = ch.run(ch.build(name), device_time=True)
        q = [w for w in s.model.monitors if w.active]
        assert q and all(0. < w.t_act < 0.9 * s.model.T and w.inc_act > 0 for w in q)


#: contacts that a sensor switches: number of captures more
SWITCHES = {'tied/gatewin': 2, 'tied/gateoff': 1, 'tied/gateboth': 2}


@pytest.mark.parametrize('name', SOME)
def test_increment_can_be_replayed(name):
    r"""The increment recorded once and repeated to the end equals the default run bit for bit, on the CPU

    The recording fails when the host reads a tensor. It is made again only when a sensor switches a contact, which changes the operations."""
    r, x = ch.run(ch.build(name), device_time=False)
    s = CrashSolver(ch.build(name), device_time=True)
    s._to_device_time()
    s._graph = g = _CpuGraph(s)
    with mock.patch.object(torch.cuda, 'synchronize'), mock.patch.object(torch.cuda, 'graph_pool_handle'):
        s.run()
    more = g.captures - 1 - SWITCHES.get(name, 0)               # the lists of pairs of the two contacts have grown
    assert 0 <= more <= (2 if name.startswith('tied') else 0) and g.replays > 0.8 * s.inc
    _equal(x, ch.state(s), 'cpu')


@cuda
@pytest.mark.parametrize('name', ch.CASES)
def test_graph_equals_eager_cuda(name):
    r"""A run replayed from CUDA graphs is bitwise the device-time run without graphs"""
    out = [ch.run(ch.build(name), device='cuda', device_time=True, cuda_graph=g)[1] for g in (False, True)]
    assert cd.differ(*out)[0] == []


@pytest.mark.parametrize('mode', MODES)
@pytest.mark.parametrize('name', SOME + ['bt/stopsensor'])
def test_restart(name, mode, tmp_path):
    r"""A run continued from a restart file written halfway equals the uninterrupted device-time run, continued in the device-time and
    in the default mode: the reset times, the locked bolts, the sensors and the state of the switched contacts are in the file"""
    kw = _kw(mode)
    a, x = ch.run(ch.build(name), **kw)
    b = CrashSolver(ch.build(name), **kw)
    for _ in range(a.inc // 2):
        b.step()
    save_restart(b, str(tmp_path / 'r.rst'))
    for q in (kw, dict(device=kw['device'], device_time=False)):
        c = CrashSolver(ch.build(name), **q)
        load_restart(c, str(tmp_path / 'r.rst'))
        c.run()
        assert c.inc == a.inc
        _equal(x, ch.state(c), mode)


BATCHED = [c for c in SOME if not c.startswith('joint')] + ['bt/stopsensor', 'bt/stopdt', 'tied/gateon', 'rigid/cylinder-imposed']


def _designs(name):
    return [ch.build(name, scale=q, end=e) for q, e in ((1., 1.), (1.07, 0.8), (0.95, 1.1))]


@pytest.mark.parametrize('mode', MODES)
@pytest.mark.parametrize('name', BATCHED)
def test_batch_equals_own_runs(name, mode):
    r"""Every design of a batch equals its own run in the device-time mode: the state bit for bit, the work, the energies
    of the contacts and what is made of them to 1e-12 of the largest energy, the resultant of a contact to 1e-12 of its normal force (summed in
    another order)"""
    kw = _kw(mode)
    s = BatchSolver(_designs(name), **kw)
    s.run()
    for v, m in zip(s.views, _designs(name)):
        o, y = ch.run(m, device=kw['device'], device_time=True)
        x = ch.state(v)
        top = max(abs(float(y[k])) for k in y if k.startswith('ALL'))
        size = lambda c, q: max(abs(float(y['%s.%s%s' % (c, q, i)])) for i in 'xyz')
        assert x.keys() == y.keys()
        bad = {}
        for k in y:
            r = re.fullmatch(r'(c\d+)\.(f|imp_)[nt][xyz]', k)       # resultants of a contact and their impulses: sums over its pairs
            if k.startswith('ALL') or k.endswith(('.error', '.energy', '.efric', '.wfric', '.edamp', '.eelastic')) or r:
                scale = size(r[1], r[2] + 'n') if r else max(top, 1.)
                if not abs(float(x[k]) - float(y[k])) <= 1e-12 * scale:
                    bad[k] = float(x[k]), float(y[k])
            elif not np.array_equal(x[k], y[k], equal_nan=True):
                bad[k] = float(np.abs(np.asarray(x[k], float) - np.asarray(y[k], float)).max())
        assert bad == {}
        end = [q.reason for q in o.model.monitors if getattr(q, 'stop', False)]
        assert (v.state, v.reason) == (('stopped', end[0]) if end else ('finished', 'end time reached'))
        assert v.inc == o.inc


@pytest.mark.parametrize('name', ['tied/gateboth', 'bt/logic', 'rigid/window', 'bt/sphere-moving'])
def test_batch_can_be_replayed(name):
    r"""The increment of all designs recorded and repeated on the CPU equals the own runs"""
    s = BatchSolver(_designs(name), device_time=True)
    s._to_device_time()
    s._graph = g = _CpuGraph(s)
    with mock.patch.object(torch.cuda, 'synchronize'), mock.patch.object(torch.cuda, 'graph_pool_handle'):
        s.run()
    assert g.replays > 0.8 * s.inc
    for v, m in zip(s.views, _designs(name)):
        x, y = ch.state(v), ch.run(m, device_time=True)[1]
        assert v.inc == y['inc'] and all(np.array_equal(x[k], y[k], equal_nan=True) for k in y if not k.startswith('ALL') and not k.endswith('.energy'))


def test_batch_refuses_pretension():
    r"""The start of the run is repeated with the preload, for one design at a time: refused with the number of the design"""
    ms = [ch.build('bt/mass'), ch.build('joint/force')]
    assert any(x.startswith('design 1: PretensionSection') for x in why_not(ms, device_time=True))
    m = [ch.build('bt/velocity') for _ in range(2)]
    m[1].monitors = []
    assert any(x.startswith('design 1: device-time mode: a load is switched by a sensor') for x in why_not(m, device_time=True))


class Reads(TorchDispatchMode):
    r"""Counts the reads of a tensor by the host; ``tolist``, which does not pass through the dispatcher on the CPU, is added by the test"""

    n = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = func._schema.name[6:]
        bools = name in ('index', 'index_put_') and any(torch.is_tensor(i) and i.dtype == torch.bool for i in args[1])
        self.n += bools or name in ('_local_scalar_dense', 'nonzero', 'masked_select', '_unique2', 'bincount')
        return func(*args, **(kwargs or {}))


@pytest.mark.parametrize('name,reads', [
    ('bt/both', 0), ('rigid/window', 0), ('hex/kerel', 0), ('bt/cylinder-friction', 0), ('rigid/sphere-moving', 0), ('joint/force', 0),
    ('joint/damped', 0), ('bt/logic', 0), ('bt/velocity+motion', 0), ('bt/stopdt', 1)])
def test_host_reads(name, reads, monkeypatch):
    r"""Reads of the host in 20 increments after the start: none for damping, walls, pretension and switched loads, one per increment for a
    limit of the time increment"""
    old, n = torch.Tensor.tolist, []
    monkeypatch.setattr(torch.Tensor, 'tolist', lambda self: n.append(1) or old(self))
    s = CrashSolver(ch.build(name), device_time=True)
    s.model.T *= 50.                                           # far from the look at the end time
    for _ in range(3):
        s.step()
    del n[:]
    with Reads() as c:
        for _ in range(20):
            s.step()
    assert c.n + len(n) == 20 * reads


def test_looks_of_a_time_sensor(monkeypatch):
    r"""Between two times of a sensor that switches a contact the host looks a few times only, and finds each switch in its increment"""
    from crashproof.explicit.sensors import DeviceMonitors
    n = []
    old = DeviceMonitors.digest
    monkeypatch.setattr(DeviceMonitors, 'digest', lambda self, row, first=False: n.append(1) or old(self, row, first))
    s = CrashSolver(ch.build('tied/gatewin'), device_time=True)
    s.run()
    assert s.inc > 250 and len(n) < 0.15 * s.inc


def test_late_look_is_an_error():
    r"""A sensor that changed before the host looked, because the increment grew more than ``DT_GROWTH`` times, ends the run"""
    s = CrashSolver(ch.build('tied/gatewin'), device_time=True)
    s.step()
    s._devmon.see = s._devmon._see = 200
    with pytest.raises(RuntimeError, match='before the host looked'):
        s.run()


@pytest.mark.parametrize('mode', MODES)
def test_not_finite(mode):
    r"""Displacements that are not finite: the run ends at the next look, at most ``NAN_EVERY`` increments later than in the default mode, or
    at its end; the reason has the time at which they appeared"""
    from crashproof.explicit.sensors import NAN_EVERY
    for f in (0.3, 0.97):
        out = []
        for kw in (dict(device=_kw(mode)['device'], device_time=False), _kw(mode)):
            m = ch.build('bt/mass')
            t = f * m.T
            m.loads.append(Load([30], 0, 1., Amplitude('table', t=[0., t, t, m.T], f=[0., 0., 1e306, 1e308])))
            m.monitors = [StopCriteria()]
            s = CrashSolver(m, **kw)
            s.run()
            out.append((m.monitors[0].reason, s.inc))
        assert 'non-finite displacements at t = ' in out[0][0] and out[0][0] == out[1][0]
        assert 0 <= out[1][1] - out[0][1] <= NAN_EVERY


@pytest.mark.parametrize('mode', MODES)
def test_sensor_events(mode, tmp_path):
    r"""The run folder has the same events of sensors in both modes, with the time and the increment of the activation, although the host reads
    the states only at its checks in the device-time mode"""
    out = []
    for kw in (dict(device=_kw(mode)['device'], device_time=False), _kw(mode)):
        s = CrashSolver(ch.build('bt/logic+motion'), **kw)
        d = str(tmp_path / str(len(out)))
        AgentOutput(s, d, hist_dt=s.model.T / 20., handle_signals=False).run()
        out.append(sorted((e['data']['sensor'], e['increment'], e['time']) for e in Run(d).events() if e['type'] == 'sensor'))
    assert len(out[0]) == 6 and [x[:2] for x in out[0]] == [x[:2] for x in out[1]]
    assert np.allclose([x[2] for x in out[0]], [x[2] for x in out[1]], rtol=0. if mode == 'cpu' else 1e-9, atol=0.)


def test_own_monitor_reads_a_sensor():
    r"""A monitor of the user finds the state of the sensors on the host after every increment, in both modes"""
    class Log:
        def __init__(self, x):
            self.x, self.rows = x, []

        def after_step(self, s):
            self.rows.append((self.x.active, self.x.t_act, s.t))
    out = []
    for dev in (False, True):
        m = ch.build('bt/velocity')
        m.monitors.append(Log(m.monitors[0]))
        s = CrashSolver(m, device_time=dev)
        s.run()
        out.append(m.monitors[1].rows)
    assert out[0] == out[1] and not out[0][0][0] and out[0][-1][0]


@pytest.mark.parametrize('dev', ['cpu', pytest.param('cuda', marks=cuda)])
def test_fixed_sum(dev):
    r"""The table of rows gives the sums of ``index_add_``: exact for integers, to round-off for others; a number without rows is 0"""
    r = np.random.default_rng(3)
    i = torch.as_tensor(r.integers(0, 40, 500), device=dev)
    i[i == 7] = 8
    for x in (r.integers(-9, 9, (500, 3)).astype(float), r.normal(size=(500, 3))):
        x = torch.as_tensor(x, device=dev)
        ref = torch.zeros(41, 3, dtype=x.dtype, device=dev).index_add_(0, i, x)
        for table in (True, False):
            y = FixedSum(i, 41, table)(x)
            assert torch.allclose(y, ref, rtol=0., atol=1e-13) and float(y[7].abs().max()) == float(y[40].abs().max()) == 0.


def test_support():
    r"""What keeps a model in the default mode, with its reason"""
    def why(name, change):
        m = ch.build(name)
        change(m)
        return CrashSolver.device_time_support(mock.Mock(model=m))[1]

    class Own(Sensor):
        def criterion(self, s):
            return False

    class OwnDamping(RayleighDamping):
        pass

    def gate(m, x, known=True):
        m.contacts[0] = GatedContact(m.contacts[0], x)
        m.monitors = [x] * known
    assert why('tied/both', lambda m: gate(m, TimeSensor(1.))) == ''
    assert 'not in model.monitors' in why('tied/both', lambda m: gate(m, TimeSensor(1.), False))
    assert 'the sensor Own, which has no evaluation on the device' in why('tied/both', lambda m: gate(m, Own()))
    assert 'not in model.monitors' in why('tied/both', lambda m: gate(m, AndSensor(TimeSensor(1.), DistanceSensor(0, 1)), True))
    assert 'more than one sensor' in why('tied/gatewin', lambda m: m.contacts.__setitem__(1, GatedContact(m.contacts[1], m.monitors[0])))
    assert 'hook OwnDamping' in why('bt/both', lambda m: add_damping(m, OwnDamping(alpha=1.)))
    assert why('bt/both', lambda m: m.monitors.append(Own())) == ''       # evaluated by the host, switches nothing


def test_host_sensor_beside_the_device():
    r"""A sensor class without an evaluation on the device, and a combination with it, are evaluated by the host after every increment: they
    stop the run at the increment of the default mode"""
    class Own(Sensor):
        def criterion(self, s):
            return float(s.u.abs().max()) > 0.2
    out = []
    for dev in (False, True):
        m = ch.build('bt/both')
        a, b = Own(), VelocitySensor(30, 1.)
        c = AndSensor(a, b)
        m.monitors = [a, b, c, StopCriteria(sensors=[c])]
        s = CrashSolver(m, device_time=dev)
        s.run()
        out.append((s.inc, s.t, m.monitors[3].reason, a.t_act))
    assert out[0] == out[1] and 'AndSensor' in out[0][2] and s.t < s.model.T


def test_kinetic_relaxation_resets_in_restart(tmp_path):
    r"""The reset times on the device are read as the list of the default mode, also after a restart"""
    out = []
    for dev in (False, True):
        s = CrashSolver(ch.build('hex/kerel'), device_time=dev)
        s.run()
        k = [w for w in s.model.walls if isinstance(w, KineticRelaxation)][0]
        out.append(list(k.resets))
    assert out[0] == out[1] and len(out[0]) > 5 and math.isclose(out[0][-1], out[1][-1])
