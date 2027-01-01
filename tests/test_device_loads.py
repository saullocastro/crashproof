r"""Loads, driven motions, pressure, rigid walls and mass scaling with the time on the device.

The reference is the default mode of the same model on the same device. The cases are those of
``verif/crash/fused/check_devloads.py``. On the CPU a run is equal bit for bit; for a smooth amplitude the reference takes the cube
as a product, as the device does (``ProductSmooth`` there). On CUDA the default mode divides by the time increment as a number, which torch replaces by a product with
its reciprocal, so the two modes agree to round-off only; a replay from CUDA graphs equals the increments without graphs bit for bit.
"""
import math
import os
import sys
from unittest import mock

import numpy as np
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'verif', 'crash', 'fused'))

import check_devloads as cd  # noqa: E402
from crashproof.explicit import fused_gravity, fused_line, fused_rbe2, fused_rbe3, fused_rigid, fused_tie_penalty, fused_tied, step_graph  # noqa: E402
from crashproof.explicit.agent_output import AgentOutput  # noqa: E402
from crashproof.explicit.determinism import set_deterministic  # noqa: E402
from crashproof.explicit.device_loads import AmplitudeTable, amplitude_why_not, to_device_scalars  # noqa: E402
from crashproof.explicit.model import Amplitude, Load, Prescribed  # noqa: E402
from crashproof.explicit.restart import load_restart, save_restart  # noqa: E402
from crashproof.explicit.sensors import GatedContact, SensorAmplitude, TimeSensor  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402
from crashproof.explicit.step_graph import StepGraph  # noqa: E402
from crashproof.results import Run  # noqa: E402

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a GPU')
DEVICES = ['cpu', pytest.param('cuda', marks=cuda)]
GRAPH = ['cpu', pytest.param('cuda', marks=cuda), pytest.param('graph', marks=cuda)]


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


def _mode(mode):
    return dict(device='cpu' if mode == 'cpu' else 'cuda', device_time=True, cuda_graph=mode == 'graph')


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('name', sorted(cd.AMPS))
def test_amplitude_table(name, device):
    r"""The table equals the amplitude called on the host at 2000 random times, at its points and beside them.

    Bit for bit on the CPU for constant and linear amplitudes; otherwise to 4 units in the last place of the largest value."""
    T = 2e-4
    a = cd.AMPS[name](T)
    p = a.points()[0]
    t = np.concatenate((np.random.default_rng(1).uniform(-0.2 * T, 2.5 * T, 2000), p, np.nextafter(p, 1.), np.nextafter(p, -1.)))
    q = AmplitudeTable(torch.device(device), torch.float64)
    q.add(Amplitude('table', t=[0., 1.], f=[0., 1.]))
    k = q.add(a)
    assert q.add(a) == k == 1
    q.build(len(t))
    q.evaluate(list(torch.as_tensor(t, device=device)))
    ref, val = np.array([a(x) for x in t]), q.A[k].cpu().numpy()
    if device == 'cpu' and name not in ('smooth', 'steps'):
        assert np.array_equal(val, ref)
    assert np.abs(val - ref).max() <= 4. * np.finfo(float).eps * np.abs(ref).max()


#: all amplitudes with the plastic shells, a jump and a smooth step with the others
TESTED = [c for c in cd.CASES if c.split('/')[0] in ('bt', 'tube', 'impact') or c.split('/')[2] in ('table', 'steps')
          or '/wall/' in c]


def _equal(x, y, mode, moving=False):
    r"""Bit for bit on the CPU (the loaded area of a pressure to round-off, and a run with a moving wall, whose mass in contact is
    added in another order, to 1e-9); on CUDA the motion, the reactions and the energies
    to 1e-6 of their largest value: a yielding shell can amplify a difference of 1e-16 in its load to 1e-8"""
    bad, rel = cd.differ(x, y)
    if mode == 'cpu':
        assert moving and rel < 1e-9 or all(k.endswith('.area') for k in bad) and rel < 1e-14, (rel, bad)
        return
    for k in ('u', 'v', 'rf', 'ALLWK', 'ALLIE', 'ALLKE'):
        assert np.abs(x[k] - y[k]).max() <= 1e-6 * np.abs(x[k]).max(), k


@pytest.mark.parametrize('mode', GRAPH)
@pytest.mark.parametrize('name', TESTED)
def test_equals_default_mode(name, mode):
    r"""Complete run in both modes: the same number of increments, the end at ``T``, and the state, reactions and energies equal
    (:func:`_equal`)"""
    kw = _mode(mode)
    r, x = cd.run(cd.build(name, product=True), device=kw['device'], device_time=False)
    s, y = cd.run(cd.build(name), **kw)
    assert s.device_time and not r.device_time and x['inc'] == y['inc'] > 40 and y['t'] == r.model.T
    assert abs(x['ALLWK']) > 0. and np.abs(x['u']).max() > 1e-3
    if '/wall/' in name:
        assert np.abs(x['w0.IN']).max() > 0. and x['w0.work'] != 0.
    _equal(x, y, mode, name in cd.MOVING)
    if mode == 'graph':
        assert s._graph.replays > 20


class _Recorder(TorchDispatchMode):
    r"""Records the tensor operations and the calls of compiled kernels (:class:`_Native`); a read of a tensor by the host is an
    error"""

    def __init__(self):
        super().__init__()
        self.ops = []
        self.native = False                                    # inside a compiled kernel

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = func._schema.name
        assert name not in ('aten::_local_scalar_dense', 'aten::nonzero', 'aten::equal', 'aten::masked_select'), 'host read: ' + name
        out = func(*args, **(kwargs or {}))
        if not self.native:
            self.ops.append((func, args, kwargs or {}, out))
        return out


class _Native:
    r"""A compiled module or block whose calls are recorded: they write into their tensors without an operation that torch sees
    (time step of the solids, rigid bodies)"""

    def __init__(self, obj, rec):
        self.obj, self.rec = obj, rec

    def __getattr__(self, name):
        fn, rec = getattr(self.obj, name), self.rec

        def call(*args):
            rec.native = True
            out = fn(*args)
            rec.native = False
            assert out is None, name                           # all results are written in place
            rec.ops.append((fn, args, {}, None))
        return call


class _Graph:
    r"""Stand-in on the CPU for ``torch.cuda.CUDAGraph``: the recorded operations, repeated on the same tensors"""

    def __init__(self, ops):
        self.ops = ops

    def replay(self):
        for func, args, kw, out in self.ops:
            new = func(*args, **kw)
            if not isinstance(func, torch._ops.OpOverload) or func.is_view or func._schema.name.startswith('aten::empty'):
                continue
            for a, b in zip(out if isinstance(out, (tuple, list)) else [out], new if isinstance(new, (tuple, list)) else [new]):
                if a is not b and isinstance(a, torch.Tensor):
                    a.copy_(b)


class _CpuGraph(StepGraph):
    r"""The step graph with recorded operations in place of CUDA graphs; the element forces (compiled) run without recording.
    A CUDA capture does not execute, so the state is put back after the recording."""

    def _capture(self, phase, pool):
        if phase == 'a2':
            g = _Graph([])
            g.replay = lambda: self.eager(self.s._dev_a2)
            return g
        old = [(t, t.clone()) for t in {id(x[3]): x[3] for x in step_graph._slots(self.s).values()}.values()]
        rec = _Recorder()
        ext, line = fused_rigid._ext, fused_line._ext
        blocks = [b.__dict__.get('x', b) for b in self.s.model.blocks]             # x: a block of one design in a batch
        blocks = [(b, b._blk) for b in blocks if hasattr(b, '_blk')]
        for b, x in blocks:
            b._blk = _Native(x, rec)
        contacts = [c.__dict__.get('x', c) for c in self.s.model.contacts]
        contacts = [c.contact if isinstance(c, GatedContact) else c for c in contacts]
        # an edge contact has its kernels in the lists on the device, made when it first acts
        contacts = [(c, '_kz') if hasattr(c, '_kz') else (c._dev, 'ext') for c in contacts if hasattr(c, '_kz') or '_dev' in vars(c)]
        contacts = [(c, name, getattr(c, name)) for c, name in contacts]
        for c, name, x in contacts:
            setattr(c, name, _Native(x, rec))
        with mock.patch.object(torch.cuda, 'CUDAGraph'), mock.patch.object(torch.cuda, 'graph', lambda g, pool: rec), \
                mock.patch.object(fused_rigid, '_ext', lambda dev: _Native(ext(dev), rec)), \
                mock.patch.object(fused_tied, '_ext', lambda dev: _Native(ext(dev), rec)), \
                mock.patch.object(fused_rbe3, '_ext', lambda dev: _Native(ext(dev), rec)), \
                mock.patch.object(fused_rbe2, '_ext', lambda dev: _Native(ext(dev), rec)), \
                mock.patch.object(fused_gravity, '_ext', lambda dev: _Native(ext(dev), rec)), \
                mock.patch.object(fused_tie_penalty, '_ext', lambda dev: _Native(ext(dev), rec)), \
                mock.patch.object(fused_line, '_ext', lambda dev: _Native(line(dev), rec)):
            super()._capture(phase, pool)
        for b, x in blocks:
            b._blk = x
        for c, name, x in contacts:
            setattr(c, name, x)
        for t, v in old:
            t.copy_(v)
        return _Graph(rec.ops)


#: all cases of the plastic shells; the table amplitude and the walls with the others
REPLAYED = [c for c in cd.CASES if c.startswith('bt/') or c.split('/')[0] in ('qeph', 'hex', 'beam', 'rigid')
            and (c.endswith('/table') or '/wall/' in c)]


@pytest.mark.parametrize('name', REPLAYED)
def test_increment_can_be_replayed(name):
    r"""The increment recorded once and repeated to the end of the step equals the default run bit for bit, on the CPU

    The recording fails when the host reads a tensor. The repetition is right only when no value of the recorded increment, such as
    the time or an amplitude, is a number in the operations."""
    r, x = cd.run(cd.build(name, product=True), device_time=False)
    s = CrashSolver(cd.build(name), device_time=True)
    s._to_device_time()
    s._graph = g = _CpuGraph(s)
    with mock.patch.object(torch.cuda, 'synchronize'), mock.patch.object(torch.cuda, 'graph_pool_handle'):
        s.run()
    assert g.captures == 1 and g.replays > 0.8 * s.inc
    _equal(x, cd.state(s), 'cpu', name in cd.MOVING)


@cuda
@pytest.mark.parametrize('name', [c for c in cd.CASES if c.split('/')[2] in ('table', 'smooth') or '/wall/' in c])
def test_graph_equals_eager_cuda(name):
    r"""A run replayed from CUDA graphs is bitwise the device-time run without graphs"""
    out = [cd.run(cd.build(name), device='cuda', device_time=True, cuda_graph=g)[1] for g in (False, True)]
    assert cd.differ(*out)[0] == []


@pytest.mark.parametrize('mode', GRAPH)
@pytest.mark.parametrize('name', ['bt/mix/table', 'bt/displacement/smooth', 'rigid/velocity/jump', 'hex/mix/steps', 'qeph/pressure/table',
                                  'rigid/wall/filter1', 'bt/wall/moving'])
def test_restart_inside_an_amplitude(name, mode, tmp_path):
    r"""A run continued from a restart file written halfway, inside the varying part of the amplitude, equals the uninterrupted
    device-time run, continued in the device-time and in the default mode"""
    kw = _mode(mode)
    a, x = cd.run(cd.build(name, product=True), **kw)
    b = CrashSolver(cd.build(name, product=True), **kw)
    for _ in range(a.inc // 2):
        b.step()
    save_restart(b, str(tmp_path / 'r.rst'))
    assert 0.2 * a.model.T < b.t < 0.8 * a.model.T
    for q in (kw, dict(device=kw['device'], device_time=False)):
        c = CrashSolver(cd.build(name, product=True), **q)
        load_restart(c, str(tmp_path / 'r.rst'))
        c.run()
        assert c.inc == a.inc
        _equal(x, cd.state(c), mode, name in cd.MOVING)


@pytest.mark.parametrize('mode', GRAPH)
def test_run_in_parts(mode):
    r"""``run(T)`` to a time inside the step, then on: the default mode does the same increments"""
    out = []
    for kw in (dict(device=_mode(mode)['device'], device_time=False), _mode(mode)):
        s = CrashSolver(cd.build('bt/mix/table'), **kw)
        s.run(0.37 * s.model.T)
        t = s.t
        s.run()
        out.append(dict(cd.state(s), t1=np.array(t)))
    assert out[0]['t1'] == pytest.approx(float(out[1]['t1']), rel=1e-12) and out[1]['t1'] < 0.4 * s.model.T
    _equal(*out, mode)


@pytest.mark.parametrize('mode', GRAPH)
@pytest.mark.parametrize('name', ['bt/mix/table', 'qeph/pressure/table', 'hex/force/table', 'bt/wall/friction', 'rigid/wall/moving', 'bt/scaled/steps',
                                  'impact/pressure/table'])
def test_history_rows(name, mode, tmp_path):
    r"""``history.h5`` of the run folder: the same quantities and rows in both modes, all values equal on the CPU (as
    :func:`_equal`); on CUDA to 1e-6 of the largest value with the same unit"""
    out = []
    for kw in (dict(device=_mode(mode)['device'], device_time=False), _mode(mode)):
        s = CrashSolver(cd.build(name, product=not kw['device_time']), **kw)
        d = str(tmp_path / str(len(out)))
        AgentOutput(s, d, hist_every=10, handle_signals=False, quasi_static=True).run()
        r = Run(d)
        out.append({k: (v['units'], np.asarray(r.history(k), float)) for k, v in r.quantities().items()})
        del out[-1]['wall_s']                                     # the clock of the machine
    x, y = out
    assert x.keys() == y.keys() and len(x['time'][1]) > 15 and np.abs(x['ALLWK'][1]).max() > 0.
    assert x['time'][1][-1] == y['time'][1][-1] == cd.build(name).T
    assert (np.diff(x['time'][1]) > 0.).all()
    top = {}
    for u, v in x.values():
        top[u] = max(top.get(u, 0.), np.nanmax(np.abs(v), initial=0.))
    bad = {}
    for k, (u, v) in x.items():
        w = y[k][1]
        assert v.shape == w.shape and np.array_equal(np.isnan(v), np.isnan(w)), k
        assert k == 'energy_error' or np.isfinite(v).all(), k         # 0/0 at the start
        d = np.nanmax(np.abs(v - w), initial=0.)
        tol = 1e-6 * top[u] if mode != 'cpu' else 1e-9 * top[u] if name in cd.MOVING else 1e-14 * top[u] if 'area' in k.lower() else 0.
        if d > tol and (mode == 'cpu' or k != 'energy_error'):         # on CUDA a ratio of round-off in the first rows
            bad[k] = d
    assert not bad


@pytest.mark.parametrize('mode', GRAPH)
def test_mass_scaling(mode):
    r"""Conventional mass scaling: a constant time increment, 1.3 times that without it, also after an increment that the caller
    chooses; the same state in both modes"""
    out = []
    for kw in (dict(device=_mode(mode)['device'], device_time=False), _mode(mode)):
        s = CrashSolver(cd.build('bt/scaled/table'), **kw)
        dt = s.dt
        assert dt == pytest.approx(s.model.dt_min_target, rel=1e-12) and dt == pytest.approx(1.3 * CrashSolver(cd.build('bt/force/table')).dt)
        for _ in range(10):
            s.step()
        s.step(0.5 * dt)
        assert s.dt == dt and s.dt_prev == 0.5 * dt
        s.run()
        assert s.dt == dt and s.inc == math.ceil(s.model.T / dt - 0.5 + 1e-9) + 1
        out.append(cd.state(s))
    _equal(*out, mode)


def test_device_scalars_keep_every_digit():
    r"""A number that goes on in device time (the work of a wall in a restart file, the time of a sensor) is not rounded to single precision"""
    class Holder:
        pass
    a = Holder()
    a.x, a.y, a.n, a.t = 0.1, np.float64(1. / 3.), 7, torch.tensor(0.7, dtype=torch.float64)
    to_device_scalars(a, ('x', 'y', 'n', 't'), mock.Mock(dev=torch.device('cpu'), dtype=torch.float64))
    assert (float(a.x), float(a.y), int(a.n), float(a.t)) == (0.1, 1. / 3., 7, 0.7)
    assert [v.dtype for v in (a.x, a.y, a.n, a.t)] == [torch.float64, torch.float64, torch.int64, torch.float64]


def test_support():
    r"""What stays in the default mode, with its reason"""
    def why(change):
        m = cd.build('bt/force/table')
        change(m)
        s = CrashSolver(m)
        ok, text = s.device_time_support()
        if not ok:
            with pytest.raises(ValueError, match='not supported'):
                CrashSolver(m, device_time=True)
        return text

    class Own(Amplitude):
        def __call__(self, t):
            return 2. * t

    assert why(lambda m: None) == ''
    sensor = SensorAmplitude(Amplitude(), TimeSensor(1e-5))
    assert 'not in model.monitors' in why(lambda m: m.loads.append(Load([3], 0, 1., sensor)))
    assert why(lambda m: (m.loads.append(Load([3], 0, 1., sensor)), m.monitors.append(sensor.sensor))) == ''
    assert 'points' in why(lambda m: m.loads.append(Load([3], 0, 1., Own())))
    assert 'points' in why(lambda m: m.prescribed.append(Prescribed([30], (1,), 'velocity', 1., lambda t: t)))
    from crashproof.explicit.rwall_shapes import RigidWallSphere

    class Wall(RigidWallSphere):                               # may read the device in methods of its own
        pass
    assert why(lambda m: m.walls.append(RigidWallSphere(5., (0., 0., 9.), nodes=[30]))) == ''
    assert 'hook Wall' in why(lambda m: m.walls.append(Wall(5., (0., 0., 9.), nodes=[30])))
    assert 'not decrease' in amplitude_why_not(Amplitude('table', t=[0., 2., 1.], f=[0., 1., 2.]))
    assert 'duration' in amplitude_why_not(Amplitude('smooth'))
