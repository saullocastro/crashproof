r"""Batches in the device-time mode: every design with its own time increment, end time, amplitudes, failure and history rows.

The reference of a design is its own run by :class:`CrashSolver` in the same mode, which finds the same increments. The designs of
a batch have other sizes, thicknesses and end times, so that their increments and the number of them differ. All arrays of nodes,
elements, contacts and walls are equal bit for bit; the energies of the batch add the work in another order (``ENERGY``).
"""
import copy
import math
import os
import sys
from unittest import mock

import numpy as np
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, 'verif', 'crash', q) for q in ('fused', 'batch')]

import check_batch as cb  # noqa: E402
import check_devloads as cd  # noqa: E402
import time_batch as tb  # noqa: E402
from test_device_loads import REPLAYED, _CpuGraph  # noqa: E402
from crashproof.explicit.agent_output import AgentOutput, node_probe  # noqa: E402
from crashproof.explicit.batch_contact import JoinedContact, joinable  # noqa: E402
from crashproof.explicit.batch_models import CHECK_EVERY, BatchSolver, _Rows, batch_models, why_not  # noqa: E402
from crashproof.explicit.contact import Type7  # noqa: E402
from crashproof.explicit.contact_extra import Type24  # noqa: E402
from crashproof.explicit.fused_contact import FusedType7, FusedType25, fuse_contacts  # noqa: E402
from crashproof.explicit.determinism import set_deterministic  # noqa: E402
from crashproof.explicit.model import Amplitude  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402
from crashproof.results import Run  # noqa: E402

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a GPU')
MODES = ['cpu', pytest.param('cuda', marks=cuda), pytest.param('graph', marks=cuda)]
#: the work is a sum over the nodes of a design first and its directions second, in a run alone over both at once: some 1e3
#: additions with a rounding of 1e-16 each
ENERGY = 1e-12


@pytest.fixture(autouse=True)
def torch_step(monkeypatch):
    r"""The device-time mode repeats the torch loops of the default mode bit for bit; the compiled ones (fused_step.py, the default on the CPU)
    add ALLKE and ALLWK in another order: test_fused_step.py"""
    monkeypatch.setattr(CrashSolver, 'compiled_step', False)


@pytest.fixture(autouse=True)
def _default_type():
    r"""``check_batch`` makes double precision the default type of torch, which would hide numbers in single precision in all later tests"""
    prev = torch.get_default_dtype()
    yield
    torch.set_default_dtype(prev)


@pytest.fixture(autouse=True)
def _deterministic():
    r"""Reproducible sums on CUDA (no effect on the CPU)"""
    prev = set_deterministic(True)
    yield
    set_deterministic(prev)


def _kw(mode):
    return dict(device='cpu' if mode == 'cpu' else 'cuda', device_time=True, **({'cuda_graph': True} if mode == 'graph' else {}))


def _own_kw(mode):
    return dict(device='cpu' if mode == 'cpu' else 'cuda', device_time=True)


def designs(name, sizes=(1., 1.13, 0.9), ends=(1., 0.8, 1.1)):
    r"""Designs of a case of ``check_devloads.py`` with other coordinates (so other increments) and end times"""
    out = []
    for q, e in zip(sizes, ends):
        m = cd.build(name, T=2e-4 * e)
        m.X0 = np.asarray(m.X0) * np.array([q, q, 1.])
        m.T = m.T * (e if name.startswith(('tube', 'impact')) else 1.)
        out.append(m)
    if '/scaled/' in name:                                     # one target for the batch
        for m in out:
            m.dt_min_target = max(x.dt_min_target for x in out)
    return out


def equal(view, own, tol=ENERGY):
    r"""All arrays bit for bit, the energies and what is made of them to ``tol`` of the largest energy"""
    x, y = cd.state(view), cd.state(own)
    assert x.keys() == y.keys()
    top = max(abs(float(y[k])) for k in y if k.startswith('ALL'))
    for k in y:
        if k.startswith('ALL'):
            assert abs(float(x[k]) - float(y[k])) <= tol * top, (k, x[k], y[k])
        else:
            assert np.array_equal(x[k], y[k], equal_nan=True), k


@pytest.mark.parametrize('mode', MODES)
@pytest.mark.parametrize('name', ['bt/mix/table', 'bt/displacement/smooth', 'bt/spin/const', 'hex/force/steps', 'qeph/pressure/table',
                                  'beam/moment/smooth', 'rigid/velocity/jump', 'rigid/wall/moving', 'bt/wall/friction', 'bt/scaled/table',
                                  'hex/gravity/table', 'rigid/rotation/steps', 'impact/pressure/table', 'tube/velocity/smooth'])
def test_equals_own_runs(name, mode):
    r"""Every design takes the increments of its own run and ends at its own end time, with a shortened last increment: loads, driven
    motions, pressure with elements that leave, gravity, walls, rigid bodies, mass scaling, contact and nodal time step."""
    s = BatchSolver(designs(name), **_kw(mode))
    s.run()
    assert s.stop and [v.state for v in s.views] == ['finished'] * 3
    n = []
    for v, m in zip(s.views, designs(name)):
        o = CrashSolver(m, **_own_kw(mode))
        o.run()
        equal(v, o)
        assert v.t == m.T and v.inc == o.inc > 20
        n.append((v.inc, v.dt_prev))
    assert len(set(n)) == 3                                    # they end at different increments


@pytest.mark.parametrize('mode', MODES)
def test_different_safety_factors(mode):
    r"""The safety factor may differ too; the default mode refuses it, with the reason."""
    def new():
        ms = designs('bt/force/table', ends=(1., 1., 1.))
        for m, f in zip(ms, (0.9, 0.6, 0.75)):
            m.dt_factor = f
        return ms
    s = BatchSolver(new(), **_kw(mode))
    s.run()
    for v, m in zip(s.views, new()):
        o = CrashSolver(m, **_own_kw(mode))
        o.run()
        equal(v, o)
    assert 'dt_factor differs' in why_not(new())[0] and not why_not(new(), device_time=True)


class Bad(Amplitude):
    r"""Load that is not a number after half of the step, or that raises on the host"""

    def __init__(self, T):
        super().__init__('table', t=[0., 0.5 * T, 0.5 * T, T], f=[1., 1., 1e305, 1e308])


@pytest.mark.parametrize('mode', MODES)
def test_failed_design_leaves_the_others(mode):
    r"""A design whose velocities overflow half way fails with its last finite increment and time; the others are not touched, although the
    host sees the failure only at its next look."""
    def new():
        ms = designs('bt/mix/table')
        ms[1].loads[0].amplitude = Bad(ms[1].T)
        return ms
    s = BatchSolver(new(), **_kw(mode))
    s.run()
    a, b, c = s.views
    assert [v.state for v in s.views] == ['finished', 'failed', 'finished']
    assert 0.45 * b.model.T < b.t < 0.55 * b.model.T and 'not finite' in b.reason and isinstance(b.error, FloatingPointError)
    ms = new()
    for v, m in ((a, ms[0]), (c, ms[2])):
        o = CrashSolver(m, **_own_kw(mode))
        o.run()
        equal(v, o)
    o = CrashSolver(ms[1], **_own_kw(mode))                    # the last good increment is that of its own run
    for _ in range(b.inc):
        o.step()
    assert o.t == b.t and math.isfinite(o.E['ALLWK'])
    o.step()
    assert not math.isfinite(o.E['ALLWK'])
    assert all(math.isfinite(e) for e in s.E.values())


class Stop:
    r"""Monitor that stops at an increment, or raises"""

    def __init__(self, inc, fail=False):
        self.at, self.fail, self.stop, self.reason = inc, fail, False, 'enough'

    def after_step(self, s):
        if s.inc == self.at:
            if self.fail:
                raise RuntimeError('monitor of the design')
            self.stop = True


@pytest.mark.parametrize('mode', MODES)
def test_monitors(mode):
    r"""A monitor stops its design, or fails, at its increment; the last state is that of the own run after as many increments."""
    name = 'impact/pressure/table'

    def new():
        ms = designs(name)
        return ms
    ms = new()
    ms[0].monitors.append(Stop(37))
    ms[2].monitors.append(Stop(61, fail=True))
    s = BatchSolver(ms, **_kw(mode))
    s.run()
    assert [(v.state, v.inc) for v in s.views][0::2] == [('stopped', 37), ('failed', 61)] and s.views[1].state == 'finished'
    assert s.views[0].reason == 'enough' and 'monitor of the design' in s.views[2].reason
    for v, m in zip(s.views, new()):
        o = CrashSolver(m, **_own_kw(mode))
        for _ in range(v.inc):
            o.step()
        equal(v, o)


@pytest.mark.parametrize('mode', MODES)
def test_dt_stop(mode):
    r"""``dt_stop`` ends a design whose increment has fallen below the fraction of its initial one, at the next look of the host"""
    s = BatchSolver(designs('bt/force/table', ends=(1., 1., 1.)), dt_stop=0.5, **_kw(mode))
    for _ in range(3):
        s.step()
    v = s.views[1]
    s.u[v.nodes, 0] = -0.7 * s.X0[v.nodes, 0]                  # elements squeezed to 30 %
    s.run()
    assert v.state == 'stopped' and 'time increment' in v.reason and v.inc <= CHECK_EVERY + 1
    assert s.views[0].state == s.views[2].state == 'finished'


@pytest.mark.parametrize('mode', MODES)
@pytest.mark.parametrize('name', ['rigid/wall/friction', 'tube/velocity/smooth'])
def test_run_folders(name, mode, tmp_path):
    r"""Each design has its run folder with its own times, equal to that of its own run: all rows of the histories, and the state at the
    end; a failed design has its error file and rows until then."""
    pytest.importorskip('h5py')

    def new():
        ms = designs(name)
        ms[1].monitors.append(Stop(45, fail=True))
        return ms
    kw = lambda m: dict(hist_every=10, probes=[node_probe('tip', [len(m.X0) - 1], 'U', comp=2)])
    ms = new()
    s = BatchSolver(ms, names=['a', 'b', 'c'], **_kw(mode))
    for k, m in enumerate(ms):
        s.output(k, str(tmp_path / ('b%d' % k)), **kw(m))
    q = s.run_outputs()
    assert [x['state'] for x in q] == ['finished', 'failed', 'finished']
    assert os.path.exists(tmp_path / 'b1' / 'error.json')
    for k, m in enumerate(new()):
        o = AgentOutput(CrashSolver(m, **_own_kw(mode)), str(tmp_path / ('o%d' % k)), handle_signals=False, **kw(m))
        if k == 1:
            with pytest.raises(RuntimeError):
                o.run()
        else:
            o.run()
        x, y = Run(str(tmp_path / ('b%d' % k))), Run(str(tmp_path / ('o%d' % k)))
        assert x.quantities().keys() == y.quantities().keys()
        top = max(np.abs(np.asarray(y.history(e), float)).max() for e in ('ALLWK', 'ALLIE', 'ALLKE'))
        for h in y.quantities():
            a, b = np.asarray(x.history(h), float), np.asarray(y.history(h), float)
            assert a.shape == b.shape and len(a) >= 5, h
            if h.startswith('ALL'):
                assert np.abs(a - b).max() <= ENERGY * top, h
            elif h not in ('wall_s', 'energy_error'):
                assert np.array_equal(a, b, equal_nan=True), h


class Syncs(TorchDispatchMode):
    r"""Counts the numbers and sizes that the host reads (on the CPU, in place of CUDA)"""
    n = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = func._schema.name.split('::')[1]
        bools = name in ('index', 'index_put_', '_index_put_impl_') and any(
            isinstance(i, torch.Tensor) and i.dtype == torch.bool for i in args[1])
        self.n += bools or name in ('_local_scalar_dense', 'nonzero', 'masked_select', '_unique2', 'bincount')
        return func(*args, **(kwargs or {}))


def test_no_synchronisation_per_increment(monkeypatch):
    r"""Far from the end of a design the host reads nothing in an increment, also with loads, walls, rigid bodies and motions;
    ``tolist`` is counted apart, because on the CPU it does not pass through the dispatcher."""
    lists = []
    old = torch.Tensor.tolist
    monkeypatch.setattr(torch.Tensor, 'tolist', lambda self: lists.append(1) or old(self))
    for name in ('bt/mix/table', 'rigid/wall/moving', 'qeph/pressure/table'):
        ms = designs(name)
        for m in ms:
            m.T *= 50.
        s = BatchSolver(ms, **_kw('cpu'))
        for _ in range(3):
            s.step()
        del lists[:]
        with Syncs() as c:
            for _ in range(CHECK_EVERY - 5):
                s.step()
        assert c.n == 0 and not lists, name


@pytest.mark.parametrize('mode', MODES)
@pytest.mark.parametrize('case', ['mixed/fused', 'shells/fused', 'tetnodal/fused', 'tet10/fused', 'pressfree/fused', 'ply/fused', 'bars/fused',
                                  'contact25/all', 'contact7/all', 'contact24/all'])
def test_blocks(case, mode):
    r"""All compiled element blocks, ties and contacts of ``check_batch.py`` against the own runs: every array bit for bit"""
    s, res = cb.run(case, 'cpu' if mode == 'cpu' else 'cuda', device_time=True, graph=mode == 'graph')
    for a, b in res:
        assert a.keys() == b.keys()
        for k in a:
            if k.startswith('E'):
                assert np.allclose(a[k], b[k], rtol=ENERGY, atol=ENERGY * np.abs(b[k]).max()), k
            else:
                assert np.array_equal(a[k], b[k], equal_nan=True), k


@pytest.mark.parametrize('name', [c for c in REPLAYED if c.endswith(('/table', '/friction', '/moving'))])
def test_increment_can_be_replayed(name):
    r"""The increment of all designs recorded and repeated on the CPU equals the own runs bit for bit

    The recording fails when the host reads a tensor. The graphs are recorded once at the start and again when a design has ended; the
    shortened last increments are repetitions too."""
    s = BatchSolver(designs(name), device_time=True)
    s._to_device_time()
    s._graph = g = _CpuGraph(s)
    with mock.patch.object(torch.cuda, 'synchronize'), mock.patch.object(torch.cuda, 'graph_pool_handle'):
        s.run()
    assert g.captures == 3 and g.replays == s.inc - 4          # one increment to see what changes, and the captures
    for v, m in zip(s.views, designs(name)):
        o = CrashSolver(m, device_time=True)
        o.run()
        equal(v, o)


@cuda
@pytest.mark.parametrize('name', ['bt/mix/table', 'rigid/wall/moving', 'tube/velocity/smooth'])
def test_graphs_are_used(name):
    r"""The graphs are captured again only when a design ends or the buffers of a contact grow; the views report the mode"""
    s = BatchSolver(designs(name), device='cuda', device_time=True, cuda_graph=True)
    s.run()
    assert s._graph.replays > 0.8 * s.inc and all(v.cuda_graph for v in s.views)


def test_graphs_are_refused():
    r"""Graphs need the device-time mode and CUDA"""
    with pytest.raises(ValueError, match='device_time=True'):
        BatchSolver(designs('bt/force/table'), device_time=False, cuda_graph=True)
    for kw in ({}, dict(device_time=True)):
        with pytest.raises(ValueError, match='cuda'):
            BatchSolver(designs('bt/force/table'), cuda_graph=True, **kw)


def test_default_mode():
    r"""Without an option the time increment stays on the host on the CPU, and is on the device on CUDA when all designs support it"""
    same = lambda: designs('bt/force/table', ends=(1., 1., 1.))
    assert not BatchSolver(same()).device_time and not BatchSolver(batch_models(same(), device_time=True)).device_time
    if not torch.cuda.is_available():
        pytest.skip('no CUDA')
    assert BatchSolver(designs('bt/force/table'), device='cuda').device_time            # different end times: only in this mode
    assert BatchSolver(batch_models(same(), device_time=True), device='cuda').device_time
    assert not BatchSolver(batch_models(same()), device='cuda').device_time
    assert not BatchSolver(same(), device='cuda', device_time=False).device_time


#: self-contact of the tubes: TYPE25 of the design study, TYPE7 where all segments within the gap act, TYPE7 with friction where the closest
#: one acts, TYPE24
KINDS = ['type25', 'type7', 'type7/friction', 'type24']


def _contact(kind, c, k):
    r"""The self-contact ``c`` of design ``k`` as another type; the gap rules of the TYPE7 differ between the designs"""
    s = c.surf1
    if kind == 'type24':
        return Type24(s, fric=0.2, iedge=1)
    kw = dict(fric=0.2, iform=2, inacti=5) if kind.endswith('friction') else {}
    return Type7(np.unique(s.segs_np), s, secondary_surface=s, igap=2, fscale_gap=(1., 0.9, 1.1)[k], gap_min=(0., 0.4, 0.5)[k], **kw)


def tubes(*sizes, kind='type25'):
    r"""Tubes of the design study, one of each element size (mm), with other wall thicknesses, at 8 times the impact velocity: the folds
    touch after 300 to 450 increments. ``kind``: type of their self-contact (``KINDS``)"""
    ms = [tb.designs('tube:%d' % q, 'all', len(sizes))[k] for k, q in enumerate(sizes)]
    for m in ms:
        m.v0 = None if m.v0 is None else 8. * np.asarray(m.v0)
        for p in m.prescribed:
            p.value = 8. * np.asarray(p.value)
    if kind != 'type25':
        for k, m in enumerate(ms):
            m.contacts = [_contact(kind, c, k) for c in m.contacts]
            assert fuse_contacts(m) == len(m.contacts) > 0
    return ms


def test_tube_with_self_contact(monkeypatch):
    r"""Tubes with other wall thicknesses crush for 600 increments, until their folds touch: they equal the own
    runs bit for bit, with the candidate searches of the own runs. The tubes lie at the same place."""
    n, old = {}, FusedType25.rebuild_dev

    def count(self, *a):
        n[id(self)] = n.get(id(self), 0) + 1
        return old(self, *a)
    monkeypatch.setattr(FusedType25, 'rebuild_dev', count)
    s = BatchSolver(tubes(10, 10, 10), device_time=True)
    keep = []                                                  # so that no id is used twice
    for _ in range(600):
        s.step()
    assert len({v.t for v in s.views}) == 3
    for v, m in zip(s.views, tubes(10, 10, 10)):
        o = CrashSolver(m, device_time=True)
        for _ in range(v.inc):
            o.step()
        equal(v, o)
        keep.append(o)
        for a, b in zip(v.model.contacts, o.model.contacts):   # the searches of the own run, not one per increment
            assert n[id(b)] < 0.2 * v.inc and a.inc_build == b.inc_build
        assert s.model.contacts[0].searches[v.index] == n[id(b)]


#: state of a pass per entity
PASS = ('hseg', 'sel', 'out', 'p0', 'pold', 'kold', 'ft', 'side', 'pshift', 'kimp', 'last', 'dsec', 'dmain')


def same_contact(a, b):
    r"""Pair forces and history of every entity, candidates and nodal arrays bit for bit; energies and resultants to round-off"""
    for p, q in zip(a.passes, b.passes):
        if isinstance(b, FusedType7):
            assert torch.equal(p.pimp, q.pimp) and torch.equal(p.fn_last[1], q.fn_last[1]) and torch.equal(p.ft_last[1], q.ft_last[1])
        for k in PASS:
            assert torch.equal(getattr(p, k), getattr(q, k)), k
        assert torch.equal(p.cand[0], q.cand[0]) and torch.equal(p.cand[1], q.cand[1])
    for k in ('stifn', 'f_prev', 'u_prev', 'u_build'):
        assert torch.equal(getattr(a, k), getattr(b, k)), k
    x, y = a.history(), b.history()
    assert x['npairs'] == y['npairs'] and x['dt_contact'] == y['dt_contact']
    top = max(abs(v) for k, v in y.items() if k not in ('npairs', 'dt_contact') and np.ndim(v) == 0)
    for k in y:
        assert np.allclose(x[k], y[k], rtol=1e-10, atol=ENERGY * top), k


@pytest.mark.parametrize('mode', MODES)
@pytest.mark.parametrize('kind', KINDS)
def test_joined_contacts(kind, mode):
    r"""Tubes with other meshes and thicknesses at the same place: their self-contacts run in one launch per pass, and every design has the
    candidates, pair forces and history of its own run bit for bit, so it does not see the elements of the others. One design stops
    half way with its last values; the others go on. Without joining the result is the same."""
    def new():
        ms = tubes(10, 8, 12, kind=kind)
        ms[1].monitors.append(Stop(533))
        return ms
    out = []
    for join in (True, False):
        s = BatchSolver(new(), join=join, **_kw(mode))
        for _ in range(600):
            s.step()
        assert len(s.model.contacts) == (1 if join else 3) and isinstance(s.model.contacts[0], JoinedContact) == join
        out.append(s)
    assert [v.inc for v in out[0].views] == [600, 533, 600]
    for v, w, m in zip(out[0].views, out[1].views, new()):
        o = CrashSolver(m, **_own_kw(mode))
        for _ in range(v.inc):
            o.step()
        c = o.model.contacts[0]
        assert c.npairs > 0
        for x in (v, w):
            equal(x, o)
            same_contact(x.model.contacts[0], c)


def test_contacts_with_other_settings_are_not_joined():
    r"""Contacts with other friction coefficients keep their own launches and give the results of the own runs"""
    def new():
        ms = tubes(8, 8, 8)
        ms[1].contacts[0].fric = 0.3
        return ms
    s = BatchSolver(new(), device_time=True)
    for _ in range(500):
        s.step()
    assert [isinstance(c, JoinedContact) for c in s.model.contacts] == [True, False]
    for v, m in zip(s.views, new()):
        o = CrashSolver(m, device_time=True)
        for _ in range(v.inc):
            o.step()
        equal(v, o)
        assert o.model.contacts[0].npairs > 0
        same_contact(v.model.contacts[0], o.model.contacts[0])


def test_joinable():
    r"""Only contacts of one compiled type with equal settings are evaluated together; the gaps of a TYPE7 may differ, its ``igap`` not"""
    def first(kind, **kw):
        m = tubes(10, kind=kind)[0]
        for k, x in kw.items():
            setattr(m.contacts[0], k, x)
        return CrashSolver(m).model.contacts[0]
    a, b, c = (first(k) for k in ('type7', 'type24', 'type25'))
    assert joinable(a, a) and joinable(b, b) and joinable(c, c)
    assert not joinable(a, b) and not joinable(b, c) and not joinable(c, a)
    assert joinable(a, first('type7', gap_min=0.7, fscale_gap=1.2, gap_max=2.))
    for kw in (dict(igap=1), dict(inacti=5), dict(iform=2)):
        assert not joinable(a, first('type7', **kw))


@pytest.mark.parametrize('kind,join', [(k, True) for k in KINDS] + [('type25', False), ('type7', False)])
def test_contacts_can_be_replayed(kind, join):
    r"""The recorded increment with self-contact, repeated on the CPU, equals the own runs bit for bit: no operation between two searches
    reads a tensor on the host. The contact forces are recorded again only when a list of candidates outgrows its memory."""
    s = BatchSolver(tubes(10, 8, 12, kind=kind), device_time=True, join=join)
    s._to_device_time()
    s._graph = g = _CpuGraph(s)
    with mock.patch.object(torch.cuda, 'synchronize'), mock.patch.object(torch.cuda, 'graph_pool_handle'):
        for _ in range(600):
            s.step()
    assert g.replays > 580 and g.captures < 15
    for v, m in zip(s.views, tubes(10, 8, 12, kind=kind)):
        o = CrashSolver(m, device_time=True)
        for _ in range(v.inc):
            o.step()
        assert o.model.contacts[0].npairs > 0
        equal(v, o)
        same_contact(v.model.contacts[0], o.model.contacts[0])


def test_refused():
    r"""What the mode does not support is refused before the models are touched, with the design and the reason."""
    ms = designs('bt/force/table')
    ms[2].monitors.append(Stop(3))
    m = copy.deepcopy(ms[1])
    m.blocks[0] = cd.structure('bt')[0].blocks[0]              # not compiled
    with pytest.raises(NotImplementedError, match='design 1: device-time mode: block Shell4 is not compiled'):
        BatchSolver([ms[0], m, ms[2]], device_time=True)
    assert not why_not(ms, device_time=True)
    assert 'T differs' in why_not(ms)[0]
    with pytest.raises(NotImplementedError, match='T differs'):
        batch_models(ms)
    a = designs('bt/scaled/table')
    a[1].dt_min_target *= 1.1
    assert 'dt_min_target differs' in why_not(a, device_time=True)[0]
    s = BatchSolver(ms, device_time=True)
    with pytest.raises(NotImplementedError, match='end times'):
        s.run(1e-5)


def test_rows():
    r"""Sums and extremes over groups of rows, with groups of one size, of other sizes, and empty ones"""
    for sizes in ([3, 3], [2, 0, 5], [0, 0], [4]):
        x = torch.arange(2. * sum(sizes), dtype=torch.float64).reshape(-1, 2) - 3.
        r, parts = _Rows(sizes, 'cpu'), torch.split(x, sizes)
        assert torch.equal(r.sum(x), torch.stack([p.sum(0) for p in parts]))
        inf = torch.full((1, 2), math.inf, dtype=torch.float64)
        assert torch.equal(r.amax(x), torch.stack([torch.cat([p, -inf]).amax(0) for p in parts]))
        assert torch.equal(r.amin(x), torch.stack([torch.cat([p, inf]).amin(0) for p in parts]))
