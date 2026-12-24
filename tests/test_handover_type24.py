r"""Hand-over of a preloaded and sheared state through a Type24 contact (contact data, format version 2):

- the state of a Type25 or Type7 contact goes to a Type24 in its symmetric mode and with a node group against a
  surface, with 1 and 5 times the penalty: the forces of the file act at ``t = 0`` and the model stays at rest;
- a state written by a Type24 goes back to a Type24 (names and forces of the groups);
- without contact data a Type24 subtracts its penetrations: warning.
"""
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_handover_friction as tf  # noqa: E402
import test_handover_type25 as th  # noqa: E402
from crashproof.explicit.contact import Surface  # noqa: E402
from crashproof.explicit.contact_extra import Type24  # noqa: E402
from crashproof.explicit.handover import apply_state, read_state, state_from_solver, write_state  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402

F, MU = tf.F, tf.MU


def _model24(mode, kfac=1., ux=None, T=1e-5, shell=False, fric=MU):
    m, upper = tf._model('type25', ux, kfac=kfac, T=T)
    if shell:
        m, _, _, upper = th.pressed(kseg=th.K0 * kfac, shell=True, T=T, fric=fric)
    c = m.contacts[0]
    k = dict(fric=fric, vis_s=0., name=c.name)
    m.contacts[0] = Type24(c.surf1, c.surf2, **k) if mode == 'sym' else \
        Type24(None, c.surf2, nodes=np.unique(c.surf1.segs_np), node_surface=c.surf1 if mode == 'surface' else None, **k)
    return m, upper


@pytest.fixture(scope='module', params=['stick', 'slip'])
def sheared(request, tmp_path_factory):
    r"""States of a Type24 that has closed during the run, symmetric and with a node group"""
    out = {}
    for mode in ('sym', 'nodes'):
        m, upper = _model24(mode, ux=tf.UX[request.param], T=1.2e-4)
        s = CrashSolver(m)
        s.run()
        assert s.E['ALLKE'] < 1e-6 * s.E['ALLIE']
        assert float(s.fcont[upper, 2].sum()) == pytest.approx(F, rel=1e-5)
        p = tmp_path_factory.mktemp('t24') / 's.npz'
        write_state(p, state_from_solver(s))
        out[mode] = s, read_state(p), upper
    return out


def _hold(m, st, s, upper, device='cpu'):
    hook = apply_state(m, st)
    s2 = CrashSolver(m, device=device)
    assert torch.allclose(s2.fcont.cpu(), s.fcont, rtol=0, atol=2e-6 * F)
    rep = [r for r in hook.report['contact'] if r['pair']]
    assert rep and sum(r['lost_force'] for r in rep) == 0. and sum(r['friction_capped'] for r in rep) == 0
    # (normal forces: on the tilted faces friction carries 2e-5 of the vertical load F)
    assert sum(r['force_t0'] for r in rep) == pytest.approx(sum(r['force_file'] for r in rep), rel=1e-9)
    e0, ke = th._balance(s2), 0.
    while s2.t < m.T * (1 - 1e-12):
        s2.step()
        ke = max(ke, s2.E['ALLKE'])
    assert ke < 1e-6 * s2.E['ALLIE']
    assert abs(th._balance(s2) - e0) < 1e-5 * e0
    assert float(s2.fcont[upper, 2].sum()) == pytest.approx(F, rel=1e-3)
    assert float(s2.fcont[upper, 0].sum()) == pytest.approx(float(s.fcont[upper, 0].sum()), rel=2e-3)


@pytest.mark.parametrize('mode,kfac', [('sym', 1.), ('sym', 5.), ('nodes', 1.), ('nodes', 5.), ('surface', 5.)])
def test_round_trip(sheared, mode, kfac):
    r"""A state written by a Type24 and applied to a Type24 stays at rest with the forces of the
    file.

    Symmetric mode, node group, and node group with its surface, with 1 and 5 times the penalty:
    contact forces at ``t = 0`` to 2e-6 of the clamping force F, then the normal force to 1e-3,
    the friction force to 2e-3, and the kinetic energy below 1e-6 of ALLIE. The file has two
    groups in the symmetric mode and one with a node group."""
    s, st, upper = sheared['sym' if mode == 'sym' else 'nodes']
    if mode == 'sym':
        assert set(st.contact) == {'UP-LOW', 'LOW-UP'}
    else:                               # one group of the node group, without the name of a surface
        assert len(st.contact) == 1
    assert all('Type24' in a['formulation'] for a in st.contact_attrs.values())
    m, _ = _model24(mode, kfac)
    _hold(m, st, s, upper)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='no CUDA device')
def test_round_trip_cuda(sheared):
    r"""The round trip of :func:`test_round_trip` on CUDA (symmetric mode, 5 times the penalty, a
    fifth of the run time): the same checks and tolerances against the forces of the CPU state."""
    s, st, upper = sheared['sym']
    m, _ = _model24('sym', 5., T=2e-6)
    _hold(m, st, s, upper, 'cuda')


def test_from_type25(kfac=5.):
    r"""The state of a Type25 (two passes) in a Type24"""
    m, upper = tf._model('type25', tf.UX['stick'], T=1.2e-4)
    s = CrashSolver(m)
    s.run()
    st = state_from_solver(s)
    m, _ = _model24('sym', kfac)
    _hold(m, st, s, upper)


def test_shells_and_missing_contact_data():
    r"""Shell faces (gap from the thickness); without contact data a Type24 starts unclamped, with a warning"""
    from crashproof.explicit.damping import RayleighDamping, add_damping
    m, upper = _model24('sym', T=8e-5, shell=True, fric=0.)
    add_damping(m, RayleighDamping(alpha=1e6))
    s = CrashSolver(m)
    s.run()
    st = state_from_solver(s)
    m, _ = _model24('sym', 2., shell=True, fric=0.)
    apply_state(m, st)
    s2 = CrashSolver(m)
    assert torch.allclose(s2.fcont, s.fcont, rtol=0, atol=2e-6 * F)
    s2.run()
    assert s2.E['ALLKE'] < 1e-6 * s2.E['ALLIE']
    m, _ = _model24('sym', shell=True, fric=0.)
    apply_state(m, st, contact=False)
    with pytest.warns(UserWarning, match='starts without the force'):
        s3 = CrashSolver(m)
    assert float(s3.fcont.abs().max()) < 1e-6 * F
