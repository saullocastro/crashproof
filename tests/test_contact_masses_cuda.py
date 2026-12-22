r"""Contact masses of massless rigid-body and tied nodes on CUDA, in the device-time mode and in
CUDA graphs (:func:`crashproof.explicit.rigid.contact_masses`)

The impact models of ``test_rigid_contact_dt`` (rigid plate with its mass on the master node or
on the card, massless plate nodes) and ``test_contact_masses_tied`` (skin tied to a block):

- CPU, device-time mode (all blocks, the TYPE25 contact and the rigid body compiled): the same
  increments as the host-time mode (the contact masses are the same tensors);
- CUDA (skipped without a GPU): the contact masses equal those of the CPU; the torch run
  (Type25, Type7) and the compiled device-time run with CUDA graphs equal the CPU runs to
  round-off, with no collapse of the time step.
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


def _run(m, n, **kw):
    s = CrashSolver(m, **kw)
    dt0 = float(s.dt)
    dts = []
    for _ in range(n):
        s.step()
        dts.append(float(s.dt))
    return s, dt0, dts


def _close(a, b, rtol):
    a, b = a.double().cpu(), b.double().cpu()
    return float((a - b).abs().max()) <= rtol * float(b.abs().max())


@pytest.mark.parametrize('mass_on', ['node', 'card'])
def test_rigid_device_time_cpu(mass_on):
    try:
        mf, rb, ct = trc._model('type25', mass_on)
        _fuse(mf)
        sd, dt0, dts = _run(mf, 400, device_time=True)
    except (RuntimeError, OSError, ImportError) as e:      # extensions not buildable here
        pytest.skip(str(e))
    mh, rb2, ct2 = trc._model('type25', mass_on)
    _fuse(mh)
    sh, dth0, dtsh = _run(mh, 400, device_time=False)
    assert ct2.npairs > 0 or float(sh.u[rb2.master, 2]) > -1.
    assert min(dts) > 0.3 * dt0
    assert _close(sd.u, sh.u, 1e-12)
    assert dts == pytest.approx(dtsh, rel=1e-12)


@cuda
@pytest.mark.parametrize('fix_rot', [True, False])
def test_rigid_contact_masses_cuda(fix_rot):
    m0, rb0, _ = trc._model(fix_rot=fix_rot)
    m1, rb1, _ = trc._model(fix_rot=fix_rot)
    s0, s1 = CrashSolver(m0), CrashSolver(m1, device='cuda')
    assert _close(contact_masses(s1), contact_masses(s0), 1e-15)


@cuda
def test_tied_contact_masses_cuda():
    m0, t0, _, _ = tcm.tied_model()
    m1, t1, _, _ = tcm.tied_model()
    s0, s1 = CrashSolver(m0), CrashSolver(m1, device='cuda')
    assert _close(contact_masses(s1), contact_masses(s0), 1e-15)


@cuda
@pytest.mark.parametrize('kind', ['type25', 'type7'])
@pytest.mark.parametrize('mass_on', ['node', 'card'])
def test_rigid_impact_cuda_torch(kind, mass_on):
    s0, dt0, dts0 = _run(trc._model(kind, mass_on)[0], 400)
    m1, rb, ct = trc._model(kind, mass_on)
    s1, dt1, dts1 = _run(m1, 400, device='cuda', device_time=False)
    assert ct.npairs > 0 or float(s1.u[rb.master, 2].cpu()) > -1.
    assert min(dts1) > 0.3 * dt1
    assert _close(s1.u, s0.u, 1e-9)
    assert dts1 == pytest.approx(dts0, rel=1e-9)


@cuda
@pytest.mark.parametrize('kind', ['type25', 'type7'])
def test_tied_impact_cuda_torch(kind):
    s0, dt0, dts0 = _run(tcm.tied_model(kind)[0], 400)
    m1, tie, ct, imp = tcm.tied_model(kind)
    s1, dt1, dts1 = _run(m1, 400, device='cuda', device_time=False)
    assert ct.npairs > 0
    assert min(dts1) > 0.3 * dt1
    assert _close(s1.u, s0.u, 1e-9)
    assert dts1 == pytest.approx(dts0, rel=1e-9)


@cuda
def test_tied_impact_cuda_fused_type25():
    from crashproof.explicit.fused_contact import fuse_contacts
    m0 = tcm.tied_model()[0]
    fuse_contacts(m0)
    s0, _, dts0 = _run(m0, 400)
    m1, tie, ct, imp = tcm.tied_model()
    fuse_contacts(m1)
    s1, dt1, dts1 = _run(m1, 400, device='cuda', device_time=False)
    assert type(ct).__name__ == 'FusedType25' and ct.npairs > 0
    assert min(dts1) > 0.3 * dt1
    assert _close(s1.u, s0.u, 1e-9)


@cuda
@pytest.mark.parametrize('mass_on', ['node', 'card'])
@pytest.mark.parametrize('fix_rot', [True, False])
def test_rigid_impact_cuda_graph(mass_on, fix_rot):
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
