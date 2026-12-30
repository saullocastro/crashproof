"""Compiled rigid bodies (:mod:`crashproof.explicit.fused_rigid`) and the device-time mode of the
crash solver (``CrashSolver(device_time=True)``), on the CPU.

- every test of ``tests/test_rigid.py`` (closed forms, ODE solutions, reactions, energy and
  momentum conservation) passes with :class:`FusedRigidBody` in place of :class:`RigidBody`;
- on the reduced crash-tube deck (compiled shells, contact and rigid bodies, random initial
  velocities) the compiled rigid bodies follow the torch ones to round-off;
- the device-time mode gives the same increments, states and energies as the default mode bit
  for bit, also when ``run`` ends at ``T`` (end-time truncation, host checks of the time) and
  for an end time inside a run (``run(T=...)``).
"""
import importlib
import os
import sys
import warnings

import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from crashproof.explicit.fused_rigid import FusedRigidBody, fuse_rigid  # noqa: E402
from crashproof.explicit.rigid import RigidBody  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402

DATA = os.path.join(HERE, 'data', 'radioss')
test_rigid = importlib.import_module('test_rigid')
RIGID_TESTS = sorted(n for n in dir(test_rigid) if n.startswith('test_'))


@pytest.fixture(autouse=True)
def torch_step(monkeypatch):
    r"""The device-time mode repeats the torch loops of the default mode bit for bit; the compiled ones (fused_step.py, the default on the CPU)
    add ALLKE and ALLWK in another order: test_fused_step.py"""
    monkeypatch.setattr(CrashSolver, 'compiled_step', False)


@pytest.mark.parametrize('name', RIGID_TESTS)
def test_rigid_tests_with_fused_bodies(name, monkeypatch):
    r"""Every test of ``tests/test_rigid.py`` passes with ``FusedRigidBody`` in place of
    ``RigidBody``.

    References and tolerances are those of the original tests."""
    monkeypatch.setattr(test_rigid, 'RigidBody', FusedRigidBody)
    getattr(test_rigid, name)()


def _tube(fuse_r=True, T=None):
    from crashproof.explicit.from_radioss import model_from_radioss
    from crashproof.explicit.fused_contact import fuse_contacts
    from crashproof.explicit.fused_shell import fuse_model
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m = model_from_radioss(os.path.join(DATA, 'tube_reduced_0000.rad'),
                               os.path.join(DATA, 'tube_reduced_0001.rad'), strict=False)
    m.rigid = [r for r in m.rigid if len(np.atleast_1d(r.slaves)) > 0]
    rng = np.random.default_rng(0)
    nodes = np.unique(np.concatenate([np.asarray(b.conn).ravel() for b in m.blocks]))
    rb = set(np.concatenate([np.atleast_1d(r.slaves) for r in m.rigid]).tolist())
    nodes = np.array([k for k in nodes if k not in rb])
    v0 = np.zeros((m.nn, 3)) if m.v0 is None else np.array(m.v0, float)
    w0 = np.zeros((m.nn, 3)) if m.w0 is None else np.array(m.w0, float)
    v0[nodes] += 50. * rng.standard_normal((len(nodes), 3))
    w0[nodes] += 10. * rng.standard_normal((len(nodes), 3))
    # spin the rigid bodies too, so that their rotation update is exercised
    for r in m.rigid:
        w0[r.master] = [3., -2., 1.]
    m.v0, m.w0 = v0, w0
    fuse_model(m)
    fuse_contacts(m)
    if fuse_r:
        fuse_rigid(m)
    if T is not None:
        m.T = T
    return m


def _state(s, m):
    return dict(u=s.u.clone(), v=s.v.clone(), w=s.w.clone(), a=s.a.clone(), t=s.t, inc=s.inc, dt=s.dt,
                E=dict(s.E), R=[r.R.clone() for r in m.rigid], ke=[float(r.kinetic_energy()) for r in m.rigid])


def _rel(a, b):
    return float((a - b).abs().max() / max(float(b.abs().max()), 1e-300))


def test_fused_rigid_tube_against_torch():
    r"""Compiled rigid bodies equal the torch ones on the reduced crash tube after 30 increments.

    Displacements, velocities, accelerations and energies agree to 1e-10 relative, the rotation
    matrices and kinetic energies of the bodies to 1e-12. Shells and contact are compiled in both
    runs."""
    out = []
    for fr in (False, True):
        m = _tube(fr)
        s = CrashSolver(m, device_time=False)
        assert all(isinstance(r, FusedRigidBody) == fr for r in m.rigid)
        for _ in range(30):
            s.step()
        out.append(_state(s, m))
    a, b = out
    for k in ('u', 'v', 'w', 'a'):
        assert _rel(b[k], a[k]) < 1e-10, k
    for k in a['E']:
        assert abs(b['E'][k] - a['E'][k]) <= 1e-10 * max(abs(a['E'][k]), 1.), k
    for x, y in zip(b['R'], a['R']):
        assert _rel(x, y) < 1e-12
    assert np.allclose(b['ke'], a['ke'], rtol=1e-12)


def test_device_time_equals_default_mode():
    r"""The device-time mode equals the default mode bit for bit after 45 increments of the crash
    tube.

    Compared are the nodal fields, time, time increment, energies and body rotations; the run
    includes two rebuilds of the contact candidates."""
    out = []
    for dtm in (False, True):
        m = _tube()
        s = CrashSolver(m, device_time=dtm)
        assert s.device_time == dtm and not s.cuda_graph
        for _ in range(45):                      # two contact rebuilds
            s.step()
        out.append(_state(s, m))
    a, b = out
    for k in ('u', 'v', 'w', 'a'):
        assert torch.equal(a[k], b[k]), k
    assert a['t'] == b['t'] and a['dt'] == b['dt'] and a['E'] == b['E']
    for x, y in zip(a['R'], b['R']):
        assert torch.equal(x, y)


@pytest.mark.parametrize('T_run', [None, 0.6])
def test_device_time_run_to_end(T_run):
    r"""``run`` to the end time, or to 0.6 of it, gives the same increments in both time modes.

    Number of increments, time, displacements and energies are equal bit for bit. The full run ends
    at exactly ``T``, and a further step does nothing."""
    out = []
    for dtm in (False, True):
        m = _tube(T=0.006)                       # about 31 increments
        s = CrashSolver(m, device_time=dtm)
        s.run(T=None if T_run is None else T_run * m.T)
        out.append(_state(s, m))
        if T_run is None:
            s.step()                             # past the end: nothing happens
            assert s.inc == out[-1]['inc']
    a, b = out
    assert a['inc'] == b['inc'] and a['t'] == b['t']
    if T_run is None:
        assert a['t'] == 0.006
    assert torch.equal(a['u'], b['u']) and a['E'] == b['E']


def test_device_time_not_supported():
    r"""With torch rigid bodies ``device_time=True`` raises a ``ValueError``; by default the mode is
    off."""
    m = _tube(fuse_r=False)
    with pytest.raises(ValueError):
        CrashSolver(m, device_time=True)
    s = CrashSolver(_tube(fuse_r=False))
    assert not s.device_time


def test_step_graph_state_slots_cpu():
    r"""The state handling of the CUDA graphs (step_graph.StepGraph) gives the device-time
    increments.

    Run without CUDA: the probe increment, the de-aliasing of the rebound slots and phases run with
    the copy-back into the previous tensors (what a capture appends to the graph) give the
    device-time increments bit for bit, and every rebound slot keeps its tensor from one increment
    to the next."""
    from crashproof.explicit.step_graph import StepGraph, _slots
    ref = None
    for use in (False, True):
        m = _tube()
        s = CrashSolver(m, device_time=True)
        for _ in range(3):
            s.step()
        if use:
            g = StepGraph(s)
            s._free = max(s._free, 1)
            s._free -= 1
            g._probe()
            s.inc += 1
            g._dealias()
            ids = None
            for k in range(40):
                s._check_point()
                g.eager(lambda: s._dev_dt(True))
                g.eager(s._dev_a1)
                g.eager(s._dev_a2)
                s._dev_rebuild()
                g.eager(s._dev_b)
                s.inc += 1
                s._free -= 1
                cur = {key: id(x[3]) for key, x in _slots(s).items()}
                if ids is not None:
                    reb = set().union(*g.changed.values())
                    assert all(cur[key] == ids[key] for key in reb if key in ids)
                ids = cur
        else:
            for _ in range(41):
                s.step()
        st = _state(s, m)
        if ref is None:
            ref = st
    for k in ('u', 'v', 'w', 'a'):
        assert torch.equal(ref[k], st[k]), k
    assert ref['t'] == st['t'] and ref['E'] == st['E'] and ref['inc'] == st['inc']
