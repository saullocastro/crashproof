r"""Friction state in a hand-over (``contact/<pair>/force_t``): Type7 (``iform`` 2) and Type25, torch and
compiled.

Two pressed elastic blocks (``test_handover_type25.pressed``) are sheared by a displacement of the top
face, a little (the interface sticks) or much (it slides), and brought to rest. The state goes to a new
model with the top face held: with the friction force of the file it stays at rest with the same
nodal forces, for any penalty stiffness; without it the shear is released.
"""
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_handover_type25 as th  # noqa: E402
import test_handover_v2 as tv  # noqa: E402
from crashproof.explicit.contact import Surface, Type7  # noqa: E402
from crashproof.explicit.damping import RayleighDamping, add_damping  # noqa: E402
from crashproof.explicit.handover import apply_state, read_state, state_from_solver, write_state  # noqa: E402
from crashproof.explicit.model import Amplitude, Prescribed  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402

MU, F = 0.2, th.F
UX = {'stick': 4e-4, 'slip': 6e-3}


def _model(kind, ux=None, kfac=1., mu=MU, T=1e-5, **kw):
    k = th.K0 * kfac
    m, ct, lower, upper = th.pressed(kseg=k, T=T, gap0=0.2 if kind == 'type7' else 0., fric=mu)
    if kind == 'type7':
        m.contacts[0] = ct = Type7(np.unique(ct.surf1.segs_np), Surface(ct.surf2.segs_np, kseg=k, name='LOW'),
                                   gap_min=0.2, vis_s=0., fric=mu, iform=2, **kw)
        ct.name = 'UP/LOW'
    if ux is not None:
        top = np.asarray(m.prescribed[1].nodes)
        ramp = Amplitude('table', t=np.array([0., 2e-5, 5e-5, 1.]), f=np.array([0., 0., 1., 1.]))
        m.prescribed[1:] = [Prescribed(top, (0,), 'displacement', ux, ramp), Prescribed(top, (1,))]
        add_damping(m, RayleighDamping(alpha=1e6))
    if kfac > 2:
        m.dt_factor = 0.3
    return m, upper


@pytest.fixture(scope='module', params=[(k, u) for k in ('type25', 'type7') for u in UX], ids=lambda p: '-'.join(p))
def sheared(request, tmp_path_factory):
    kind, u = request.param
    m, upper = _model(kind, UX[u], T=1.2e-4)
    s = CrashSolver(m)
    s.run()
    assert s.E['ALLKE'] < 1e-6 * s.E['ALLIE']
    Q = float(-s.fcont[upper, 0].sum())
    # the top has stopped: the sliding interface is at rest just below the limit
    assert 50. < Q < 0.8 * MU * F if u == 'stick' else 0.95 * MU * F < Q <= MU * F
    p = tmp_path_factory.mktemp('st') / 's.npz'
    write_state(p, state_from_solver(s))
    return kind, u, s, read_state(p), upper


@pytest.mark.parametrize('kfac', [1., 5.])
@pytest.mark.parametrize('fused', th.FUSED)
def test_friction_state_holds(sheared, fused, kfac):
    r"""A sheared contact state handed over with its friction forces stays at rest.

    At ``t = 0`` the contact forces are those of the file (2e-6 of the clamping force F) and none is
    cut at the friction limit. Afterwards the energy balance holds to 1e-5 and the friction force to
    2e-3, with 1 and 5 times the penalty stiffness. The largest kinetic energy is below 5e-3 of that
    of the control run without the friction forces, where the shear is released."""
    kind, u, s, st, upper = sheared
    if kind == 'type7' and fused:
        pytest.skip('Type7 has no compiled version')
    out = {}
    for with_ft in (True, False):
        for d in st.contact.values():
            assert 'force_t' in d
        m, _ = _model(kind, kfac=kfac, T=1e-5)
        keep = {k: d.pop('force_t') for k, d in st.contact.items()} if not with_ft else {}
        hook = apply_state(m, st)
        for k, v in keep.items():
            st.contact[k]['force_t'] = v
        s2 = th._compile(m, fused)
        if with_ft:
            assert torch.allclose(s2.fcont.cpu(), s.fcont, rtol=0, atol=2e-6 * F)
            rep = [r for r in hook.report['contact'] if r['pair']]
            assert sum(r['friction_t0'] for r in rep) == pytest.approx(sum(r['friction_file'] for r in rep), rel=1e-6)
            assert sum(r['friction_capped'] for r in rep) == 0
            e0 = th._balance(s2)
        ke = 0.
        while s2.t < m.T * (1 - 1e-12):
            s2.step()
            ke = max(ke, s2.E['ALLKE'])
        if with_ft:
            assert abs(th._balance(s2) - e0) < 1e-5 * e0
            assert torch.allclose(s2.fcont.cpu()[:, 0].sum(), s.fcont[:, 0].sum(), rtol=0, atol=1e-3 * F)
            assert float(s2.fcont[upper, 0].sum()) == pytest.approx(float(s.fcont[upper, 0].sum()), rel=2e-3)
        out[with_ft] = ke
    assert out[True] < 5e-3 * out[False], out          # the state itself leaves 2e-7 to 5e-7


def test_shares_limit_and_warnings(preloaded):
    r"""Type7: a node on the edge of two segments (two pairs) gets the force of the file once; a force
    above the friction limit is cut; without friction, or with ``slip`` alone, warnings"""
    s, blk, ct = preloaded
    st = state_from_solver(s)
    d, = st.contact.values()
    assert 'force_t' not in d                       # no friction in this contact
    ids = list(d['node_id'])
    i, j = ids.index(tv.NE), ids.index(2 * tv.NE + 1)
    ft = np.zeros((len(ids), 3))
    ft[i], ft[j] = [300., -400., 7.], [3000., 4000., 0.]
    d['force_t'] = ft
    m, _, c2 = tv.two_bolts(fric=MU)
    hook = apply_state(m, st)
    s2 = CrashSolver(m)
    lim = MU * float(d['force'][j])
    assert MU * d['force'][i] > 500. and lim < 5e3
    np.testing.assert_allclose(s2.fcont[tv.NE, :2].numpy(), [300., -400.], rtol=1e-6)
    np.testing.assert_allclose(s2.fcont[2 * tv.NE + 1, :2].numpy(), [0.6 * lim, 0.8 * lim], rtol=1e-4)
    r, = [r for r in hook.report['contact'] if r['pair']]
    assert r['friction_capped'] == 1 and r['slipping'] == 1
    assert r['friction_t0'] == pytest.approx(500. + lim, rel=1e-4)
    m, _, c2 = tv.two_bolts()
    with pytest.warns(UserWarning, match='no friction'):
        apply_state(m, st)
    CrashSolver(m)
    del d['force_t']
    d['slip'] = np.ones((len(ids), 2))
    m, _, c2 = tv.two_bolts(fric=MU)
    with pytest.warns(UserWarning, match='slip is not used without'):
        apply_state(m, st)
    CrashSolver(m)
    d['force_t'] = np.zeros((len(ids), 2))
    with pytest.raises(ValueError, match='force_t'):
        st.check_contact()


preloaded = tv.preloaded


@pytest.mark.parametrize('fused', th.FUSED)
def test_stiffer_penalty_stays_at_rest(sheared, fused):
    r"""5 times the penalty over 3e-5 s, the case whose vibration grew from 2e-7 to 5e-3 mJ (cp_followups7): the
    Type25 pairs start with a fifth of the stiffness, and loaded with the full and unloaded with the reduced
    stiffness of the penetration-jump law. Now they keep the reduced one: no growth, clamping force kept"""
    kind, u, s, st, upper = sheared
    if u == 'slip' or (kind == 'type7' and fused):
        pytest.skip('one state; Type7 has no compiled version')
    m, _ = _model(kind, kfac=5., T=3e-5)
    apply_state(m, st)
    s2 = th._compile(m, fused)
    if kind == 'type25':
        kold = [p.kold[p.pold > 0].cpu().clone() for p in m.contacts[0].passes]
        assert all(bool((torch.isfinite(p.kimp) == (p.pold > 0)).all()) for p in m.contacts[0].passes)
    ke = []
    while s2.t < m.T * (1 - 1e-12):
        s2.step()
        ke.append(s2.E['ALLKE'])
    n = len(ke) // 4
    assert max(ke[-n:]) <= 1.5 * max(ke[:n]) and max(ke) < 1e-6 * s2.E['ALLIE'], (max(ke[:n]), max(ke[-n:]))
    assert float(s2.fcont[upper, 2].sum()) == pytest.approx(F, rel=1e-3)
    if kind == 'type25':
        for k0, p in zip(kold, m.contacts[0].passes):
            np.testing.assert_allclose(p.kold[p.pold > 0].cpu(), k0, rtol=1e-6)


def test_reduced_stiffness_ends_when_the_pair_opens(sheared):
    r"""Lifted off and pressed again, the pairs have the stiffness of the model"""
    kind, u, s, st, upper = sheared
    if kind == 'type7' or u == 'slip':
        pytest.skip('Type25, one state')
    m, _ = _model(kind, kfac=5.)
    apply_state(m, st)
    s2 = CrashSolver(m)
    c = m.contacts[0]
    s2.step()
    assert any(bool(torch.isfinite(p.kimp).any()) for p in c.passes)
    s2.u[upper, 2] += 0.05
    c.forces(s2, 1e-9)
    assert not any(bool(torch.isfinite(p.kimp).any()) for p in c.passes)
