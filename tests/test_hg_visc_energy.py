r"""Booking of the viscous hourglass work of the shells (``hg_visc_energy``).

``'trapezoid'`` books the work with the mean of the viscous forces at both ends of the increment, the
work of the nodal forces; ``'end'`` (default) with their value at its end. Torch and compiled:

- one element from rest under a constant hourglass velocity (the viscous forces jump in the first
  increment): the internal energy equals the trapezoidal work of the nodal forces and moments with
  ``'trapezoid'``, not with ``'end'``; the motion is the same;
- a free element with an initial hourglass velocity: energy balance;
- compiled = torch to round-off with ``'trapezoid'`` (cases ``*+hgv`` of ``check_cases.py``).
"""
import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'verif', 'crash', 'fused'))

check_cases = pytest.importorskip('check_cases')
from crashproof.explicit import fused_shell  # noqa: E402
from crashproof.explicit.model import CrashModel, Prescribed  # noqa: E402
from crashproof.explicit.plane_stress import ElasticPlaneStress  # noqa: E402
from crashproof.explicit.shell4 import Shell4, ShellQEPH  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='no CUDA device')
HGV = [k for k in check_cases._variants() if '+hgv' in k]
SQ = np.array([[0., 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0]])
G = np.array([1., -1., 1., -1.])
#: velocity component of each hourglass mode: (dof, amplitude)
MODES = {'in-plane': (0, 1.), 'warping': (2, 1.), 'rotation': (3, 0.1)}


def _block(cls, booking, fused, **kw):
    # large viscous coefficients: the elastic part is much smaller
    kw = dict(kw, **(dict(dn=0.1, dm=0.) if cls is ShellQEPH else dict(hm=0.1, hf=0.1, hr=0.1)))
    if fused:
        cls = {Shell4: fused_shell.FusedShell4, ShellQEPH: fused_shell.FusedShellQEPH}[cls]
    return cls([[0, 1, 2, 3]], 1., ElasticPlaneStress(210000., 0.3, 7.85e-9), hg_visc_energy=booking, **kw)


def _driven(cls, mode, booking, fused=False, n=6, v=2e4):
    b = _block(cls, booking, fused)
    d, a = MODES[mode]
    vel = np.zeros((4, 6))
    vel[:, d] = a * v * G
    m = CrashModel(X0=SQ, rot=np.ones(4, bool), blocks=[b], T=1., dt_factor=0.2,
                   prescribed=[Prescribed(np.arange(4), tuple(range(6)), 'velocity', vel)])
    s = CrashSolver(m)
    f0, m0, u0, t0, W = s.fint.clone(), s.mint.clone(), s.u.clone(), s.th.clone(), 0.
    for _ in range(n):
        s.step()
        W += float((0.5 * (f0 + s.fint) * (s.u - u0)).sum() + (0.5 * (m0 + s.mint) * (s.th - t0)).sum())
        f0, m0, u0, t0 = s.fint.clone(), s.mint.clone(), s.u.clone(), s.th.clone()
    return W, float(b.eint.sum()), float(b.ehg.sum()), s.u.clone()


@pytest.mark.parametrize('fused', [False, True])
@pytest.mark.parametrize('cls', [Shell4, ShellQEPH])
@pytest.mark.parametrize('mode', list(MODES))
def test_trapezoid_books_the_work_of_the_forces(cls, mode, fused):
    r"""With ``'trapezoid'`` the internal energy is the trapezoidal work of the nodal forces.

    One element from rest under a constant hourglass velocity. The difference to the work is below 5
    % of that with ``'end'``; the motion is the same, and the two energies differ only in the
    hourglass part (1e-9)."""
    W, ie, hg, u = _driven(cls, mode, 'trapezoid', fused)
    We, iee, hge, ue = _driven(cls, mode, 'end', fused)
    assert torch.equal(u, ue) and W == We
    assert hge > 1.001 * hg > 0.
    assert abs(ie - W) < 0.05 * abs(iee - W), (W, ie, iee)
    assert iee - ie == pytest.approx(hge - hg, rel=1e-9)      # only the viscous part differs


@pytest.mark.parametrize('cls', [Shell4, ShellQEPH])
def test_energy_balance_of_a_free_element(cls):
    r"""Decaying hourglass vibration: error of the energy balance (first order in the time step with ``'end'``,
    second order, from the kinetic energy, with ``'trapezoid'``)"""
    err = {}
    for booking in ('end', 'trapezoid'):
        v0, w0 = np.zeros((4, 3)), np.zeros((4, 3))
        v0[:, 0], v0[:, 2], w0[:, 0] = 2e3 * G, 2e3 * G, 100. * G
        kw = {} if cls is ShellQEPH else dict(hg_energy='trapezoid')
        s = CrashSolver(CrashModel(X0=SQ, rot=np.ones(4, bool), blocks=[_block(cls, booking, False, **kw)], v0=v0, w0=w0,
                                   T=2e-5, dt_factor=0.1))
        e0 = s.E['ALLKE']
        err[booking] = 0.
        while s.t < s.model.T * (1 - 1e-12):
            s.step()
            err[booking] = max(err[booking], abs(s.E['ALLKE'] + s.E['ALLIE'] - e0) / e0)
    assert err['trapezoid'] < 0.5 * err['end'], err


@pytest.mark.parametrize('name', HGV)
def test_compiled_equals_torch(name):
    r"""Compiled shells with ``hg_visc_energy='trapezoid'`` against torch, to
    1e-12 over 150 increments."""
    base, opts = check_cases._variants()[name]
    d, _, _ = check_cases.run_pair(check_cases.ALL[base], 150, opts=opts)
    bad = {k: v for k, v in d.items() if not isinstance(v, str) and v > 1e-12}
    assert not bad, (name, bad)


@cuda
@pytest.mark.parametrize('name', HGV)
def test_cuda(name):
    r"""Shells with ``hg_visc_energy='trapezoid'``, compiled against torch, both on CUDA (1e-11)."""
    base, opts = check_cases._variants()[name]
    d, _, _ = check_cases.run_pair(check_cases.ALL[base], 150, 'cuda', opts)
    bad = {k: v for k, v in d.items() if not isinstance(v, str) and v > 1e-11}
    assert not bad, (name, bad)


def test_unknown_value():
    r"""An unknown value of ``hg_visc_energy`` raises ``ValueError``."""
    with pytest.raises(ValueError, match='hg_visc_energy'):
        _block(Shell4, 'other', False)


def test_readers_and_run_metadata(tmp_path):
    r"""``hg_visc_energy`` of both readers reaches the 4-node shells (default ``'end'``) and the value is in
    ``manifest.json``; the motion of the deck does not depend on it"""
    import json
    import warnings
    from crashproof.explicit.agent_output import AgentOutput, solver_summary
    from crashproof.explicit.from_abaqus import model_from_abaqus
    from crashproof.explicit.from_radioss import model_from_radioss, solver_from_radioss
    sys.path.insert(0, os.path.join(ROOT, 'tests'))
    import test_from_radioss as tr
    import test_tied as tt
    rad = tr.write_deck(str(tmp_path))
    inp = str(tmp_path / 'a.inp')
    with open(inp, 'w') as f:
        f.write(tt.ABQ_CHAIN.strip('\n') + '\n')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for kw, val in (({}, 'end'), (dict(hg_visc_energy='trapezoid'), 'trapezoid')):
            for m in (model_from_radioss(rad, **kw), model_from_abaqus(inp, **kw)):
                got = [b.hg_visc_energy for b in m.blocks if hasattr(b, 'hg_visc_energy')]
                assert got and set(got) == {val}
            s = solver_from_radioss(model_from_radioss(rad, **kw))
            AgentOutput(s, str(tmp_path / val), hist_every=1, arrays=False, inputs=[]).start()
            with open(tmp_path / val / 'manifest.json') as f:
                assert json.load(f)['solver']['hg_visc_energy'] == val
        for reader, path in ((model_from_radioss, rad), (model_from_abaqus, inp)):
            with pytest.raises(ValueError, match='hg_visc_energy'):
                reader(path, hg_visc_energy='other')
        s.model.blocks[0].hg_visc_energy = 'end'
        assert solver_summary(s)['hg_visc_energy'] == 'mixed'
        s.model.blocks = []
        assert solver_summary(s)['hg_visc_energy'] is None
