r"""Design checks (strength, quasi-static, natural frequencies) in the other modes of the solver.

A composite and a metal panel in compiled blocks run with the time increment on the device, on CUDA and with CUDA
graphs, under loads that vary in time. The reference is the default CPU run of the same model.
"""
import json
import os
import sys

import numpy as np
import pytest
import torch

from crashproof.explicit.agent_output import AgentOutput
from crashproof.explicit.composite import LayeredSection, Ply
from crashproof.explicit.failure_index import Rule, StrengthAssessment
from crashproof.explicit.fused_shell import fuse_model
from crashproof.explicit.model import Amplitude, CrashModel, Load, Prescribed
from crashproof.explicit.modes import lowest_modes
from crashproof.explicit.plane_stress import J2JohnsonCookPlaneStress, JohnsonCookHardening
from crashproof.explicit.ply_damage import HashinCriterion, PlyDamage
from crashproof.explicit.shell4 import Shell4, ShellQEPH
from crashproof.explicit.solver import CrashSolver

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a GPU')
MODES = [pytest.param(dict(device_time=True), id='cpu-device_time'),
         pytest.param(dict(device='cuda', device_time=False), id='cuda', marks=cuda),
         pytest.param(dict(device='cuda', device_time=True), id='cuda-device_time', marks=cuda),
         pytest.param(dict(device='cuda', device_time=True, cuda_graph=True), id='cuda-graph', marks=cuda)]


def solver(kind, T=1., **kw):
    r"""Cantilever panel of 6 x 4 shells that damages plies or yields the metal, under a load that
    rises in 5e-6 and then falls, and a sudden load"""
    x, y = np.meshgrid(np.linspace(0., 30., 7), np.linspace(0., 20., 5), indexing='ij')
    X = np.stack([x.ravel(), y.ravel(), 0. * x.ravel()], 1)
    i = np.arange(len(X)).reshape(7, 5)
    c = np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)
    if kind == 'plies':
        m = PlyDamage(135e3, 9e3, 0.3, 5e3, 1.6e-9, HashinCriterion(2200., 1200., 60., 150., 80., 75.), (12., 10., 0.6, 1.2))
        b, p = ShellQEPH(c, 1., LayeredSection([Ply(0.25, a, m) for a in (0., 90., 90., 0.)])), 60.
    else:
        b, p = Shell4(c, 1., J2JohnsonCookPlaneStress(70e3, 0.3, 2.7e-9, JohnsonCookHardening(200., 300., 0.5, c=0.02, eps_dot0=1.))), 30.
    tip = i[-1]
    mod = CrashModel(X0=X, rot=np.ones(len(X), bool), blocks=[b], T=T, prescribed=[Prescribed(i[0], (0, 1, 2, 3, 4, 5))],
                     loads=[Load(tip, 2, p, Amplitude('table', t=[0., 5e-6, 1e-3], f=[0., 1.2, 0.2])), Load(tip, 0, 20. * p)])
    assert fuse_model(mod) == 1
    return CrashSolver(mod, **kw)


@pytest.mark.parametrize('kind', ['plies', 'metal'])
@pytest.mark.parametrize('kw', MODES)
def test_strength_equals_cpu(kind, kw):
    r"""Envelope after 180 increments, evaluated every 10: reserve factors to 1e-7, the same ply and mode where the factor is
    below 100, and all envelope tensors on the device of the solver"""
    out = []
    for q in ({}, kw):
        s = solver(kind, **q)
        a = StrengthAssessment(every=10)
        a.setup(s)
        s.model.monitors.append(a)
        for _ in range(180):
            s.step()
        assert a.n_eval == 18
        assert all(v.device.type == s.dev.type for v in a._env[0].values())
        out.append((a.envelope(0), a.summary()))
    (r, x), (t, y) = out
    assert r['rf'].min() < 1. and np.allclose(t['rf'], r['rf'], rtol=1e-7, atol=0.)
    k = r['rf'] < 100.
    assert (r['label'][k] == t['label'][k]).all() and np.allclose(r['time'], t['time'], rtol=1e-9)
    assert (x['parts'][0]['ply'], x['parts'][0]['mode']) == (y['parts'][0]['ply'], y['parts'][0]['mode'])


@pytest.mark.parametrize('kw', MODES)
def test_interlaminar_shear_equals_cpu(kw):
    r"""Transverse shear rules in all ways to run: reserve factors of the CPU to 1e-7, the same ply, interface and position; a strength
    in the plane is checked at the same time and governs some elements"""
    out = []
    for q in ({}, kw):
        s = solver('plies', **q)
        a = StrengthAssessment([Rule('interlaminar', dict(S13=15., S23=9.)), Rule('hashin')], every=10)
        a.setup(s)
        s.model.monitors.append(a)
        for _ in range(180):
            s.step()
        assert a.n_eval == 18 and all(v.device.type == s.dev.type for v in a._env[0].values())
        out.append((a.envelope(0), a.fields()))
    (r, x), (t, y) = out
    n = (r['label'] < 2).sum()                                 # labels 0 and 1: interlaminar
    assert 0 < n < len(r['rf']) and np.allclose(t['rf'], r['rf'], rtol=1e-7, atol=0.)
    k = r['rf'] < 100.
    for q in ('label', 'ply', 'interface', 'point'):
        assert (r[q][k] == t[q][k]).all(), q
    assert np.allclose(r['zeta'][k], t['zeta'][k], equal_nan=True) and (x['RF_interface'][k] == y['RF_interface'][k]).all()


@pytest.mark.parametrize('kind', ['plies', 'metal'])
@pytest.mark.parametrize('kw', MODES)
def test_modes_leave_the_run_unchanged(kind, kw):
    r"""``lowest_modes`` before the first increment (frequencies of the CPU to 1e-6) and twice during the run: the state is
    bitwise that of a run without it"""
    a, b = [solver(kind, **kw) for _ in range(2)]
    f = lowest_modes(b, 3).frequency
    assert np.allclose(f, lowest_modes(solver(kind), 3).frequency, rtol=1e-6)
    for _ in range(3):
        for _ in range(60):
            a.step(), b.step()
        for k in ('u', 'v', 'w', 'th', 'a', 'fint', 'mint'):
            assert torch.equal(getattr(a, k), getattr(b, k)), k
        for k, v in a.model.blocks[0].__dict__.items():
            if isinstance(v, torch.Tensor):
                assert torch.equal(torch.nan_to_num(v), torch.nan_to_num(getattr(b.model.blocks[0], k))), k
        assert {k: float(v) for k, v in a.E.items()} == {k: float(v) for k, v in b.E.items()}
        try:
            lowest_modes(b, 2)
        except NotImplementedError as e:                 # points that yield or fail
            assert 'not smooth' in ' '.join(str(e).split())
    assert float(a.E['ALLDMD' if kind == 'plies' else 'ALLPD']) > 1e-2 * float(a.E['ALLIE'])


@pytest.mark.parametrize('kw', MODES)
def test_run_folder_equals_cpu(tmp_path, kw):
    r"""Run folder with both checks: the same verdict, and the values of the quasi-static criteria to 1e-6"""
    out = []
    for i, q in enumerate(({}, kw)):
        s = solver('plies', T=2e-4, **q)
        a = AgentOutput(s, str(tmp_path / str(i)), hist_every=10, arrays=False, handle_signals=False,
                        strength=StrengthAssessment(every=10, required_rf=1.5), quasi_static=True)
        out.append(a.run())
    x, y = [r['quasi_static'] for r in out]
    assert x['verdict'] == y['verdict'] and x['failed'] == y['failed'] and x['period'] == pytest.approx(y['period'], rel=1e-6)
    v, w = [{c['name']: c['value'] for c in z['criteria']} for z in (x, y)]
    assert v.keys() == w.keys() and any(isinstance(z, float) for z in v.values())
    for k in v:
        assert v[k] == (pytest.approx(w[k], rel=1e-6) if isinstance(v[k], float) else w[k]), k
    assert out[0]['strength']['min_rf'] == pytest.approx(out[1]['strength']['min_rf'], rel=1e-7)


def test_graph_slots_keep_their_tensors():
    r"""A slot that the host binds to another tensor between two increments gets the tensor of the capture back, with the new value;
    another shape, or a tensor of two slots, asks for a new capture. (Runs on the CPU: nothing is captured.)"""
    from crashproof.explicit.step_graph import StepGraph
    s = solver('metal', device_time=True)
    s.step()
    g = StepGraph(s)
    g.changed = {}
    g._hold()
    assert g.keep() == 0
    u, v = s.u, s.v
    s.u, s.v = v, u + 1.                                       # exchanged: the sources are read first
    x, y = v.clone(), u + 1.
    assert g.keep() == 2 and s.u is u and s.v is v
    assert torch.equal(u, x) and torch.equal(v, y) and g.kept == {'u': 1, 'v': 1} and g.changed == {}
    s.u = u[:-1]
    assert g.keep() == 1 and g.changed is None and g.held == [] and g.keep() == 0


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=cuda)])
def test_increment_after_a_deletion_in_graphs(device, request, monkeypatch):
    r"""Row 426 of ``verif/crash/matrix``: ``TimeStepErosion`` deletes the element that sets the increment. The graphs (on the CPU recorded
    operations) used the time step of the deleted element once more; the run is that of the device-time mode, bit for bit"""
    request.addfinalizer(lambda d=torch.get_default_dtype(): torch.set_default_dtype(d))
    torch.set_default_dtype(torch.float64)
    folder = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'verif', 'crash', 'matrix')
    monkeypatch.syspath_prepend(folder)
    import ways
    from crashproof.explicit.determinism import set_deterministic
    monkeypatch.setattr(ways, 'DEVICE', device)
    request.addfinalizer(lambda d=set_deterministic(True): set_deterministic(d))
    with open(os.path.join(folder, 'rows.json')) as f:
        row = json.load(f)[426]
    assert row['delete'] == 'dt-erosion' and row['mat'] == 'ccf3d'
    H = []
    a = ways.state(ways.go(ways.attach(CrashSolver(ways.new(row, 'compiled'), device=device, device_time=True)), H), H)
    b = ways.recorded(row)
    assert a['N'][0] == b['N'][0] and a['N'][1] == b['N'][1]
    assert np.array_equal(a['n:u'], b['n:u']) and np.array_equal(a['E@'], b['E@'])


class _Rebind:
    r"""Monitor that binds a part of the state to new tensors, and the time steps to a new dict"""

    def after_step(self, s):
        if s.inc % 7 == 0:
            s.a = s.a.clone()
            s._dt_last = {k: x.clone() for k, x in s._dt_last.items()}


@cuda
@pytest.mark.parametrize('case', ['erosion', 'rebind'])
def test_graphs_leave_other_memory_alone(case, request):
    r"""CUDA graphs write only into tensors that are still in use: state and strength envelope are bit for bit those of the device-time
    mode without graphs

    ``erosion``: row 284 of ``verif/crash/matrix``. ``TimeStepErosion`` bound the time steps of the joints to new tensors in every
    increment; the graphs went on writing into the old memory, which then held the envelope. ``rebind``: a monitor that does the same."""
    request.addfinalizer(lambda d=torch.get_default_dtype(): torch.set_default_dtype(d))
    torch.set_default_dtype(torch.float64)
    if case == 'erosion':
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        sys.path.insert(0, os.path.join(root, 'verif', 'crash', 'matrix'))
        import models
        import ways
        with open(os.path.join(root, 'verif', 'crash', 'matrix', 'rows.json')) as f:
            row = json.load(f)[284]
        assert row['delete'] == 'dt-erosion' and row['output'] == 'strength' and row['joint'] == 'cohesive-contact', models
        make = lambda **kw: CrashSolver(ways.new(row, 'compiled'), device='cuda', device_time=True, **kw)
    else:
        make = lambda **kw: solver('metal', device='cuda', device_time=True, **kw)
    out = []
    for graph in (False, True):
        s = make(cuda_graph=graph)
        a = StrengthAssessment(every=5)
        a.setup(s)
        s.model.monitors += [a] + ([_Rebind()] if case == 'rebind' else [])
        spare = []
        for _ in range(100):
            s.step()
            # zeros in freed memory of the same sizes stay zero
            spare = spare[-60:] + [torch.zeros_like(x) for x in s._dt_last.values() for _ in range(3)]
            assert not any(bool(x.any()) for x in spare)
        out.append([x.clone() for e in a._env if e is not None for x in e.values()] + [s.u.clone(), s.v.clone()])
    g = s._graph
    # the cohesive contact notes the masses when the host asks for its time steps
    assert g.replays > 50 and set(g.kept) <= ({'_m'} if case == 'erosion' else set(g.kept)) and (case == 'erosion' or g.kept), (g.captures, g.kept)
    assert case == 'rebind' or g.captures == 1
    assert all(torch.equal(x, y) for x, y in zip(*out))
