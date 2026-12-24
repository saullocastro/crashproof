r"""Contact masses of massless rigid-body and tied nodes on CUDA, in the device-time mode and in
CUDA graphs (:func:`crashproof.explicit.rigid.contact_masses`)

The impact models of ``test_rigid_contact_dt`` (rigid plate with its mass on the master node or
on the card, massless plate nodes) and ``test_contact_masses_tied`` (skin tied to a block):

- CPU, device-time mode (all blocks, the TYPE25 contact and the rigid body compiled): the same
  increments as the host-time mode (the contact masses are the same tensors);
- CUDA (skipped without a GPU): the contact masses equal those of the CPU; the torch run
  (Type25, Type7) and the compiled device-time run with CUDA graphs equal the CPU runs to
  round-off, with no collapse of the time step (the rigid-plate Type7 impact loses its
  lateral symmetry after the first contact increments: its displacements and time steps
  are compared over the first 70 increments, before round-off has grown).
"""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_contact_masses_tied as tcm  # noqa: E402
import test_rigid_contact_dt as trc  # noqa: E402
from crashproof.explicit.rigid import contact_masses  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='no CUDA device')


@pytest.fixture(autouse=True)
def _f64():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def _fuse(m):
    from crashproof.explicit.fused_contact import fuse_contacts
    from crashproof.explicit.fused_rigid import fuse_rigid
    from crashproof.explicit.fused_shell import fuse_model
    fuse_model(m)
    fuse_contacts(m)
    fuse_rigid(m)
    return m


def _run(m, n, track=None, snap=None, **kw):
    r"""Run n increments; with ``track`` (a contact) also its largest number of pairs; with
    ``snap`` the displacements after that increment in ``s.u_snap``"""
    s = CrashSolver(m, **kw)
    dt0 = float(s.dt)
    dts = []
    pmax = 0
    for k in range(n):
        s.step()
        dts.append(float(s.dt))
        if track is not None:
            pmax = max(pmax, int(track.npairs))
        if snap is not None and k + 1 == snap:
            s.u_snap = s.u.clone()
    if track is not None:
        return s, dt0, dts, pmax
    return s, dt0, dts


def _close(a, b, rtol):
    a, b = a.double().cpu(), b.double().cpu()
    return float((a - b).abs().max()) <= rtol * float(b.abs().max())


@pytest.mark.parametrize('mass_on', ['node', 'card'])
def test_rigid_device_time_cpu(mass_on):
    r"""Device-time against host-time mode on the CPU, compiled rigid-plate TYPE25 impact.

    Contact takes place. After 400 increments the displacements and all the time steps agree to 1e-12, and the time step
    stays above 0.3 of the initial one (no collapse at the massless rigid nodes)."""
    mf, rb, ct = trc._model('type25', mass_on)
    _fuse(mf)
    sd, dt0, dts = _run(mf, 400, device_time=True)
    mh, rb2, ct2 = trc._model('type25', mass_on)
    _fuse(mh)
    sh, dth0, dtsh, pmax = _run(mh, 400, track=ct2, device_time=False)
    assert pmax > 0                      # the plate hit the block
    assert min(dts) > 0.3 * dt0
    assert _close(sd.u, sh.u, 1e-12)
    assert dts == pytest.approx(dtsh, rel=1e-12)


@cuda
@pytest.mark.parametrize('fix_rot', [True, False])
def test_rigid_contact_masses_cuda(fix_rot):
    r"""The contact masses of the rigid-plate model on CUDA equal those of the CPU to 1e-15 of the
    largest one (round-off), with the rotations of the plate fixed and free."""
    m0, rb0, _ = trc._model(fix_rot=fix_rot)
    m1, rb1, _ = trc._model(fix_rot=fix_rot)
    s0, s1 = CrashSolver(m0), CrashSolver(m1, device='cuda')
    assert _close(contact_masses(s1), contact_masses(s0), 1e-15)


@cuda
def test_tied_contact_masses_cuda():
    r"""The contact masses of the tied-skin model on CUDA equal those of the CPU to 1e-15 of the
    largest one (round-off)."""
    m0, t0, _, _ = tcm.tied_model()
    m1, t1, _, _ = tcm.tied_model()
    s0, s1 = CrashSolver(m0), CrashSolver(m1, device='cuda')
    assert _close(contact_masses(s1), contact_masses(s0), 1e-15)


@cuda
@pytest.mark.parametrize('kind', ['type25', 'type7'])
@pytest.mark.parametrize('mass_on', ['node', 'card'])
def test_rigid_impact_cuda_torch(kind, mass_on):
    r"""Rigid-plate impact with the torch contacts, CUDA against CPU.

    Contact takes place. Displacements and time steps agree to 1e-9: over 400 increments for Type25, over the first
    70 for Type7, where the loss of lateral symmetry amplifies round-off afterwards. The time
    step stays above 0.3 of the initial one."""
    # Type7: the frictionless impact of the plate breaks its lateral symmetry from increment
    # ~55 (contact from 50); a 1e-15 perturbation of X0 on the CPU grows by 2.6 per increment
    # to 1e-2 at increment 100 (also on the base commit), so the displacements and time steps
    # are compared over the first 70 increments
    snap = 70 if kind == 'type7' else None
    s0, dt0, dts0 = _run(trc._model(kind, mass_on)[0], 400, snap=snap)
    m1, rb, ct = trc._model(kind, mass_on)
    s1, dt1, dts1, pmax = _run(m1, 400, track=ct, snap=snap, device='cuda', device_time=False)
    assert pmax > 0                      # the plate hit the block
    assert min(dts1) > 0.3 * dt1
    if snap:
        assert _close(s1.u_snap, s0.u_snap, 1e-9)
        assert dts1[:snap] == pytest.approx(dts0[:snap], rel=1e-9)
    else:
        assert _close(s1.u, s0.u, 1e-9)
        assert dts1 == pytest.approx(dts0, rel=1e-9)


@cuda
@pytest.mark.parametrize('kind', ['type25', 'type7'])
def test_tied_impact_cuda_torch(kind):
    r"""Impact on the tied skin with the torch contacts, CUDA against CPU: displacements and time
    steps agree to 1e-9 over 400 increments, contact takes place, and the time step stays above
    0.3 of the initial one."""
    s0, dt0, dts0 = _run(tcm.tied_model(kind)[0], 400)
    m1, tie, ct, imp = tcm.tied_model(kind)
    s1, dt1, dts1, pmax = _run(m1, 400, track=ct, device='cuda', device_time=False)
    assert pmax > 0                      # the impactor hit the tied skin (contact over by the end)
    assert min(dts1) > 0.3 * dt1
    assert _close(s1.u, s0.u, 1e-9)
    assert dts1 == pytest.approx(dts0, rel=1e-9)


@cuda
def test_tied_impact_cuda_fused_type25():
    r"""Impact on the tied skin with the compiled TYPE25, CUDA against CPU: the displacements after
    400 increments agree to 1e-9, contact takes place, and the time step stays above 0.3 of the
    initial one."""
    from crashproof.explicit.fused_contact import fuse_contacts
    m0 = tcm.tied_model()[0]
    fuse_contacts(m0)
    s0, _, dts0 = _run(m0, 400)
    m1, tie, ct, imp = tcm.tied_model()
    fuse_contacts(m1)
    s1, dt1, dts1, pmax = _run(m1, 400, track=ct, device='cuda', device_time=False)
    assert type(ct).__name__ == 'FusedType25' and pmax > 0
    assert min(dts1) > 0.3 * dt1
    assert _close(s1.u, s0.u, 1e-9)


@cuda
@pytest.mark.parametrize('mass_on', ['node', 'card'])
@pytest.mark.parametrize('fix_rot', [True, False])
def test_rigid_impact_cuda_graph(mass_on, fix_rot):
    r"""Compiled rigid-plate TYPE25 impact replayed as CUDA graphs, against the CPU run.

    In the deterministic mode the displacements and time steps agree to 1e-9 over 400
    increments. More than 300 increments are graph replays, and the time step stays above 0.3 of
    the initial one."""
    from crashproof.explicit.determinism import set_deterministic
    set_deterministic(True)
    try:
        m0 = _fuse(trc._model('type25', mass_on, fix_rot)[0])
        s0, _, dts0 = _run(m0, 400)
        m1, rb, ct = trc._model('type25', mass_on, fix_rot)
        _fuse(m1)
        s1, dt1, dts1 = _run(m1, 400, device='cuda', device_time=True, cuda_graph=True)
    finally:
        set_deterministic(False)
    g = s1._graph
    assert g.captures >= 1 and g.replays > 300
    assert min(dts1) > 0.3 * dt1
    assert float(s1.u[rb.master, 2].cpu()) != 0.
    assert _close(s1.u, s0.u, 1e-9)
    assert dts1 == pytest.approx(dts0, rel=1e-9)
