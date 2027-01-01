r"""Guard of the recorded increment (``crashproof/explicit/step_guard.py``, ``verif/crash/matrix/guard.py``): it finds faults that are put in, and
none in features that had them; numbers of an RBE2 stay on the device; the state of a run in double precision has no tensor in single precision.

The reference of a repeated increment is the same run in the device-time mode without recording, or in the default mode.
"""
import os
import sys
import warnings
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, 'verif', 'crash', 'matrix'), os.path.dirname(os.path.abspath(__file__))]

import guard  # noqa: E402
import test_device_loads as tdl  # noqa: E402
import ways  # noqa: E402
from crashproof.explicit import step_guard  # noqa: E402
from crashproof.explicit.fused_shell import fuse_model  # noqa: E402
from crashproof.explicit.model import CrashModel, Prescribed  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402
from crashproof.explicit.truss import Truss  # noqa: E402

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a GPU')
SMALL = {'shell': 'shell4', 'mat': 'elastic'}


@pytest.fixture(autouse=True)
def _quiet():
    r"""No warnings; single precision as the default type of torch, as in the programs of users, whatever ran before"""
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        yield
    torch.set_default_dtype(prev)


def kinds(row):
    status, text, faults = guard.check(row)
    assert status == 'ran', text
    return {k for k, _, _ in faults}, faults


#: an RBE2 in the nodal time step and in kinetic relaxation read numbers on the host; the others hold many tensors outside the slots
ROWS = [dict(SMALL, kin='rbe2', contact='type7', dt='nodal'), dict(SMALL, kin='rbe2', hook='kinetic'),
        dict(SMALL, kin='tie-chain', contact='type25', dt='nodal'), dict(SMALL, line='spring13-massless', joint='fasteners'),
        dict(SMALL, kin='rigid-moved', hook='kinetic', sensor='gate-contact', contact='type24')]


@pytest.mark.parametrize('row', ROWS, ids=lambda r: '-'.join(list(r.values())[2:]))
def test_no_fault(row):
    r"""No fault of any kind, single precision included"""
    assert kinds(row)[1] == []


@pytest.mark.parametrize('row', ROWS[:2], ids=['nodal', 'kinetic'])
def test_rbe2_in_all_modes(row):
    r"""Torch and compiled in the default mode, device time, recorded: the same to round-off; at least one restart from rest"""
    out = {}
    for kind, dt in (('torch', False), ('compiled', False), ('compiled', True)):
        H = []
        s = CrashSolver(ways.new(row, kind), device_time=dt)
        out[kind, dt] = ways.state(ways.go(s, H), H)
        if row.get('hook'):
            assert len(s.model.walls[0].resets) > 0
    out['recorded', True] = ways.recorded(row)
    for k, x in out.items():
        assert ways.judge([(out['torch', False], x)])[0] in ('bit', 'round'), k


@cuda
@pytest.mark.parametrize('row', ROWS, ids=lambda r: '-'.join(list(r.values())[2:]))
def test_graphs_cuda(row):
    r"""CUDA graphs against the device-time mode without them"""
    out = []
    for g in (False, True):
        H = []
        s = CrashSolver(ways.new(row, 'compiled'), device='cuda', device_time=True, cuda_graph=g)
        out.append(ways.state(ways.go(s, H), H))
    assert s._graph.replays > 20
    assert ways.judge([tuple(out)])[0] in ('bit', 'round')


class Extra:
    r"""A wall whose state is not seen by the graph: ``x.f`` scales a force on a free node"""

    def __init__(self, s, how):
        self.how, self.n = how, 0
        self.box = SimpleNamespace(f=torch.ones((), dtype=s.dtype, device=s.dev))

    def act(self, s):
        self.n += 1
        if self.how == 'read':
            s.fext[3, 2] += 1e-3 * float(s._t)
        elif self.how == 'mask':
            s.fext[s.fext[:, 2] > 1e30] = 0.
        elif self.how == 'number':
            s.fext[3, 2] += 1e-6 * self.n
        elif self.how == 'tensor':
            self.box.f = self.box.f * 1.01
            s.fext[3, 2] += 1e-3 * self.box.f
        elif self.how == 'moved':
            s.fext[3, 2] += 1e-3 * self.box.f


def planted(how, monkeypatch):
    r"""Every solver calls an :class:`Extra` at the start of the phase ``b``"""
    old = CrashSolver._dev_b

    def b(self):
        if '_extra' not in vars(self):
            self._extra = Extra(self, how)
        self._extra.act(self)
        old(self)
    monkeypatch.setattr(CrashSolver, '_dev_b', b)
    monkeypatch.setattr(Extra, '__module__', 'crashproof.test')     # the walk looks into objects of the package


@pytest.mark.parametrize('how, kind', [('read', 'read'), ('mask', 'read'), ('number', 'number')])
def test_planted_fault_is_found(how, kind, monkeypatch):
    planted(how, monkeypatch)
    found, faults = kinds(SMALL)
    assert kind in found and (how == 'mask' or 'value' in found or 'number' in found), faults


def graphed(s, every=None):
    r"""Run with the stand-in of the graphs; ``every(s)`` between the increments"""
    s._to_device_time()
    s._graph = tdl._CpuGraph(s)
    with mock.patch.object(torch.cuda, 'synchronize'), mock.patch.object(torch.cuda, 'graph_pool_handle'):
        return steps(s, every)


def steps(s, every=None):
    for i in range(40):
        s.step()
        if every is not None and i == 20:
            every(s)
    return s


def test_replaced_state_is_refused_by_name(monkeypatch):
    r"""A phase that reads a tensor and binds a new one in its place, which the graph does not copy back"""
    planted('tensor', monkeypatch)
    with pytest.raises(RuntimeError, match=r"phase b reads and replaces SimpleNamespace.f, which is not a slot"):
        graphed(CrashSolver(ways.new(SMALL, 'compiled'), device_time=True))


@pytest.mark.parametrize('whole', [False, True], ids=['tensor', 'holder'])
def test_tensor_replaced_by_the_host_is_seen(whole, monkeypatch):
    r"""A tensor that is no slot, or the object that holds it, is replaced between two increments: new graphs, the results of a run without"""
    planted('moved', monkeypatch)

    def every(s):
        f = torch.full_like(s._extra.box.f, 7e3)
        if whole:
            s._extra.box = SimpleNamespace(f=f)
        else:
            s._extra.box.f = f
    a = steps(CrashSolver(ways.new(SMALL, 'compiled'), device_time=True), every)
    b = graphed(CrashSolver(ways.new(SMALL, 'compiled'), device_time=True), every)
    c = steps(CrashSolver(ways.new(SMALL, 'compiled'), device_time=True))
    assert b._graph.captures == 2 and 'SimpleNamespace.f' in b._graph.kept
    assert torch.equal(a.u, b.u) and not torch.equal(a.u, c.u)


def test_host_reads_names_the_line():
    r"""Reads of numbers and arrays, and operations whose size depends on values; not an addition, an index with numbers, or a fill"""
    x = torch.arange(4.)
    with step_guard.HostReads('b', strict=False, everywhere=True) as r:
        x[torch.tensor([1, 2])] = x[2:] + 1.
        x.fill_(2.)
        assert r.found == []
        float(x[0]), bool(x[0] > 0), x.tolist(), x.numpy(), x[x > 1], torch.nonzero(x), torch.unique(x)
    assert len(r.found) == 7 and all('test_step_guard.py' in at for _, at in r.found)
    with step_guard.HostReads('b') as r:                       # tensors of the host may be read
        float(x[0])
    with pytest.raises(RuntimeError, match='phase b: _local_scalar_dense at test_step_guard'):
        with step_guard.HostReads('b', everywhere=True):
            float(x[0])


@pytest.mark.parametrize('kind', ['truss', 'rows'])
def test_state_stays_double(kind):
    r"""No tensor of the state is in single precision after the start of the device-time mode, with single precision as the default type of torch,
    in which a Python number becomes a tensor"""
    if kind == 'truss':
        m = CrashModel(np.array([[0., 0., 0.], [10., 0., 0.], [20., 0., 0.]]), v0=np.array([[0., 0., 0.], [0., 0., 0.], [1., 0., 0.]]))
        m.blocks.append(Truss(np.array([[0, 1], [1, 2]]), 25., 70000., 0.3, 2.7e-6))
        m.prescribed.append(Prescribed([0], (0, 1, 2), 'fixed'))
        m.T = 1e-1
        fuse_model(m)
        s = [CrashSolver(m, device_time=True)]
    else:
        s = [CrashSolver(ways.new(r, 'compiled'), device_time=True) for r in ROWS]
    for q in s:
        for _ in range(5):
            q.step()
        assert q.inc == 5 and guard.singles(q) == set()
        assert {x.dtype for x in q._E_t.values()} == {torch.float64}


def test_lists_of_the_graph_are_no_state():
    r"""A second recording of one phase (the lists of a contact have grown) must not take the notes of the first one for a tensor of the state, which the
    next increment would find replaced"""
    s = CrashSolver(ways.new(SMALL, 'compiled'), device_time=True)
    s._to_device_time()
    s._graph = tdl._CpuGraph(s)
    s._graph.loose = {'b': [('x', s, 'u', s.u)]}
    found = step_guard.tensors(s)
    assert any(q[1] is s and q[2] == 'u' for q in found.values()) and not any('StepGraph' in q[0] or '_CpuGraph' in q[0] for q in found.values())


def test_checked_increment_after_the_probe():
    r"""The increment that is run to see what the phases replace, followed by one of another length that is not recorded (the last of a run, or one that is
    given): the length of the increment before keeps its value"""
    def go(graph):
        s = CrashSolver(ways.new(SMALL, 'compiled'), device_time=True)
        s._to_device_time()
        if graph:
            s._graph = tdl._CpuGraph(s)
        with mock.patch.object(torch.cuda, 'synchronize'), mock.patch.object(torch.cuda, 'graph_pool_handle'):
            n = 0
            while n < 2 or graph and not s._graph.ready():
                s.step()
                n += 1
            assert n == 2
            s.step(0.3 * s.dt)
            dtp = float(s._dtp)
            s.step(0.5 * s.dt)
            for _ in range(5):
                s.step()
        return s, dtp
    (a, da), (b, db) = go(False), go(True)
    assert b._graph.captures == 1 and da == db
    assert all(torch.equal(getattr(a, k), getattr(b, k)) for k in ('u', 'v', 'w', 'a'))
