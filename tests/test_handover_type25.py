r"""Hand-over of a preloaded state through a Type25 contact (torch and compiled, CPU).

An elastic block (3 x 3 hexahedra) is pressed on a wider one (4 x 4, not matching) by nodal
loads, once with solid faces (zero gap) and once with shell plates on them (gap from the
thickness); the static state goes to a new model:

- without contact data (v1) the penetrations of the state act (same penalty: at rest);
- with contact data (v2) the forces of the file act at ``t = 0`` with any penalty stiffness;
- opening and closing the contact afterwards conserves energy;
- a contact whose setup would remove penetrations warns; unsupported options raise.
"""
import numpy as np
import pytest
import torch

from crashproof.explicit import handover as ho
from crashproof.explicit.contact import Surface, Type25
from crashproof.explicit.damping import RayleighDamping, add_damping
from crashproof.explicit.handover import apply_state, read_state, state_from_solver, write_state
from crashproof.explicit.hex8r import ElasticSolid, Hex8R
from crashproof.explicit.model import CrashModel, Load, Prescribed
from crashproof.explicit.plane_stress import ElasticPlaneStress
from crashproof.explicit.shell4 import Shell4
from crashproof.explicit.solver import CrashSolver

E, NU, RHO = 210000., 0.3, 7.85e-9
F = 2000.
K0 = 2e5            # segment stiffness, N/mm
# kinetic / strain energy of a state at rest: the imported element stresses give the internal
# forces to 3e-5 F, which leaves a vibration of 5e-8 to 1e-7 (independent of the contact)
REST = 5e-7


def _hexes(n, L, z0, z1, x0, n0):
    xs = np.linspace(x0, x0 + L, n + 1)
    X = [[x, y, z] for z in (z0, z1) for y in xs for x in xs]
    g = lambda i, j, k: n0 + k * (n + 1) ** 2 + j * (n + 1) + i
    conn, bot, top = [], [], []
    for j in range(n):
        for i in range(n):
            lo = [g(i, j, 0), g(i + 1, j, 0), g(i + 1, j + 1, 0), g(i, j + 1, 0)]
            up = [g(i, j, 1), g(i + 1, j, 1), g(i + 1, j + 1, 1), g(i, j + 1, 1)]
            conn.append(lo + up)
            bot.append(lo[::-1])
            top.append(up)
    return X, conn, np.array(bot), np.array(top)


def pressed(kseg=K0, shell=False, load=F, T=1e-5, v0=0., gap0=0., size=(0.6, 2.8), **kw):
    r"""Lower block 4 x 4 x 1 mm (4 x 4 x 1, bottom fixed), upper block 2.8 x 2.8 x 1 mm (3 x 3 x 1)
    pushed down by ``load``; ``shell``: 0.2 mm shells on both contact faces; ``size``: first
    coordinate and length of the upper block (nodes of the lower one closer than 0.5 mm to its
    border are taken by its solid face, see :func:`test_nodes_beside_a_solid_face`)"""
    t = 0.2 if shell else 0.
    Xl, cl, _, topl = _hexes(4, 4., 0., 1., 0., 0)
    Xu, cu, botu, topu = _hexes(3, size[1], 1. + t + gap0, 2. + t + gap0, size[0], len(Xl))
    X = np.array(Xl + Xu)
    lower, upper = np.arange(len(Xl)), np.arange(len(Xl), len(X))
    b1 = Hex8R(np.array(cl), ElasticSolid(E, NU, RHO), hourglass='physical')
    b2 = Hex8R(np.array(cu), ElasticSolid(E, NU, RHO), hourglass='physical')
    blocks, rot = [b1, b2], np.zeros(len(X), bool)
    b1.elem_id, b2.elem_id = np.arange(1, 17), np.arange(101, 110)
    if shell:
        for segs, i0 in ((topl, 201), (botu, 301)):
            s = Shell4(segs, t, ElasticPlaneStress(E, NU, RHO), N=3)
            s.elem_id = np.arange(i0, i0 + len(segs))
            blocks.append(s)
            rot[segs] = True
    ct = Type25(Surface(botu, thick=t, kseg=kseg, name='UP'), Surface(topl, thick=t, kseg=kseg, name='LOW'),
                vis_s=0., **kw)
    ct.name = 'general contact UP/LOW'
    tn = np.unique(topu)
    v = np.zeros_like(X)
    v[upper, 2] = v0
    # the upper block slides nowhere: x, y of its top face fixed
    m = CrashModel(X, rot=rot, blocks=blocks, contacts=[ct], T=T, v0=v,
                   loads=[Load(tn, 2, -load / len(tn))] if load else [],
                   prescribed=[Prescribed(np.unique(np.array(cl)[:, :4]), (0, 1, 2)), Prescribed(tn, (0, 1))])
    return m, ct, lower, upper


@pytest.fixture(scope='module', params=[False, True], ids=['solid', 'shell'])
def state(request):
    # lowest mode ~5e6 rad/s: the damping settles it within 40 time constants of 2e-6 s
    m, ct, lower, upper = pressed(shell=request.param, T=8e-5)
    add_damping(m, RayleighDamping(alpha=1e6))
    s = CrashSolver(m)
    s.run()
    assert s.E['ALLKE'] < 0.01 * REST * s.E['ALLIE']
    assert float(s.fcont[upper, 2].sum()) == pytest.approx(F, rel=1e-6)
    return request.param, s, ct


def _start(shell, st, fused=False, v2=True, T=1e-5, **kw):
    m, ct, lower, upper = pressed(shell=shell, T=T, **kw)
    if kw.get('kseg', K0) > 2 * K0:
        # K0 is the stiffness of the elements themselves; above 2 K0 this contact is unstable with
        # the default step factor 0.9, with or without a hand-over
        m.dt_factor = 0.3
    hook = apply_state(m, st, contact=v2)
    if fused:
        fc = pytest.importorskip('crashproof.explicit.fused_contact')
        assert fc.fuse_contacts(m)
        ct = m.contacts[0]
    return CrashSolver(m), ct, hook, upper


def _balance(s):
    return s.E['ALLKE'] + s.E['ALLIE'] + s.E['ALLCT'] - s.E['ALLWK']


def test_export_two_passes(state, tmp_path):
    shell, s, ct = state
    st = state_from_solver(s)
    assert set(st.contact) == {'UP-LOW', 'LOW-UP'}
    assert st.contact_attrs['LOW-UP']['secondary'] == 'LOW'
    # the two passes carry the load together; penetrating nodes have negative gaps
    assert sum(d['force'].sum() for d in st.contact.values()) == pytest.approx(F, rel=1e-4)
    for d in st.contact.values():
        assert ((d['gap'] < 0) == (d['force'] > 0)).all()
    write_state(tmp_path / 's.npz', st)
    r = read_state(tmp_path / 's.npz')
    np.testing.assert_array_equal(r.contact['LOW-UP']['force'], st.contact['LOW-UP']['force'])


@pytest.mark.parametrize('fused', [False, True])
def test_v1_own_penetrations_hold(state, fused):
    r"""Same penalty, no contact data: the penetrations of the state are the clamping. The forces
    differ from those of the state by 1e-5 F: its pairs have 0.9995 to 1 times the penalty
    stiffness, from the penetration-jump law during the loading"""
    shell, s, ct = state
    st = state_from_solver(s, contact=False)
    s2, c2, hook, upper = _start(shell, st, fused)
    assert torch.allclose(s2.fcont, s.fcont, rtol=0, atol=1e-4 * F)
    assert hook.report['contact'][0]['own_penetrations'] and hook.report['contact'][0]['penetrating'] > 0
    s2.run()
    assert s2.E['ALLKE'] < REST * s2.E['ALLIE']


@pytest.mark.parametrize('fused', [False, True])
@pytest.mark.parametrize('kfac', [0.1, 1., 5.])
def test_v2_forces_hold_with_another_penalty(state, kfac, fused):
    shell, s, ct = state
    st = state_from_solver(s)
    s2, c2, hook, upper = _start(shell, st, fused, kseg=K0 * kfac)
    assert torch.allclose(s2.fcont, s.fcont, rtol=0, atol=1e-8 * F)
    rep = [r for r in hook.report['contact'] if r['pair']]
    assert len(rep) == 2 and all(r['lost_nodes'] == 0 for r in rep)
    for r in rep:
        assert r['force_t0'] == pytest.approx(r['force_file'], rel=1e-10)
    assert s2.E['ALLCT'] == pytest.approx(sum(r['energy_t0'] for r in rep), rel=1e-10)
    e0 = _balance(s2)
    s2.run()
    assert s2.E['ALLKE'] < REST * s2.E['ALLIE']
    assert abs(_balance(s2) - e0) < 1e-6 * e0
    if kfac != 1.:      # without the contact data the forces are wrong
        s1, c1, _, _ = _start(shell, st, fused, v2=False, kseg=K0 * kfac)
        assert abs(float(s1.fcont[upper, 2].sum()) / F - 1.) > 0.3


@pytest.mark.parametrize('fused', [False, True])
def test_one_sided_file(state, fused):
    r"""A file of a one-sided contact (Abaqus: secondary nodes only): its forces act once; the
    nodes of the main surface start without force although they penetrate"""
    shell, s, ct = state
    st = state_from_solver(s)
    del st.contact['LOW-UP']
    d = st.contact['UP-LOW']
    d['force'] = np.where(d['force'] > 0, F / (d['force'] > 0).sum(), 0.)
    s2, c2, hook, upper = _start(shell, st, fused)
    f = np.zeros(s2.nn)
    f[d['node_id']] = d['force']
    np.testing.assert_allclose(s2.fcont[upper, 2].numpy(), f[upper], atol=1e-8 * F)
    assert any(r.get('zero_force', 0) > 0 for r in hook.report['contact'])


@pytest.mark.parametrize('fused', [False, True])
@pytest.mark.parametrize('kfac', [0.3, 5.])
def test_opening_and_closing_conserves_energy(state, kfac, fused):
    r"""The load is reduced: the upper block jumps off and is thrown back; energy balance. The
    error is that of the time integration (9 times smaller with a third of the time step), so the
    step is small"""
    shell, s, ct = state
    st = state_from_solver(s)
    m, c2, lower, upper = pressed(kseg=K0 * kfac, shell=shell, load=0.2 * F, T=2e-5)
    m.dt_factor = 0.2
    apply_state(m, st)
    if fused:
        fc = pytest.importorskip('crashproof.explicit.fused_contact')
        assert fc.fuse_contacts(m)
    s2 = CrashSolver(m)
    e0, emax, on = _balance(s2), 0., []
    while s2.t < m.T:
        s2.step()
        emax = max(emax, abs(_balance(s2) - e0))
        on.append(m.contacts[0].npairs > 0)
    on = np.array(on)
    assert (~on).any() and on[np.argmin(on):].any()          # opened and closed again
    assert emax < 0.02 * e0


@pytest.mark.parametrize('fused', [False, True])
def test_nodes_beside_a_solid_face(fused):
    r"""Nodes of the lower block 0.45 mm beside the upper one: Type25 takes them for penetrating
    its solid face by 0.45 mm and, by the penetration-jump law, gives them a small force. The
    hand-over keeps these forces with their low stiffness, at any penalty"""
    size = (0.45, 3.)
    m, ct, lower, upper = pressed(size=size, T=8e-5)
    add_damping(m, RayleighDamping(alpha=1e6))
    s = CrashSolver(m)
    s.run()
    st = state_from_solver(s)
    d = st.contact['LOW-UP']
    side = d['gap'] < -0.4
    assert side.sum() == 6 and (d['force'][side] > 1e-3 * F).any()
    s2, c2, hook, _ = _start(False, st, fused, kseg=5 * K0, size=size)
    assert torch.allclose(s2.fcont, s.fcont, rtol=0, atol=1e-8 * F)
    assert sum(r.get('beside', 0) for r in hook.report['contact']) == int((d['force'][side] > 0).sum())
    s2.run()
    assert s2.E['ALLKE'] < REST * s2.E['ALLIE']


def test_compiled_equals_torch(state):
    r"""Same start, and the same motion to round-off over the first increments. Later round-off
    decides ties (the node at the centre of the symmetric model changes the sub-triangle of its
    segment; the penetration-jump law has no tolerance on solid faces, whose gap is zero), so
    only the forces are compared"""
    shell, s, ct = state
    st = state_from_solver(s)
    a = _start(shell, st, False, kseg=3 * K0)
    b = _start(shell, st, True, kseg=3 * K0)
    for pa, pb in zip(a[1].passes, b[1].passes):
        assert torch.equal(pa.gs, pb.gs)
        assert torch.allclose(pa.kold, pb.kold, rtol=1e-12) and torch.allclose(pa.pold, pb.pold, rtol=1e-9)
    assert b[1].energy == pytest.approx(a[1].energy, rel=1e-12)
    for i in range(100):
        a[0].step()
        b[0].step()
        if i < 10:
            assert torch.allclose(a[0].u, b[0].u, rtol=0, atol=1e-11 * float(s.u.abs().max()))
    assert torch.allclose(a[0].fcont, b[0].fcont, rtol=0, atol=1e-3 * F)
    assert b[1].energy == pytest.approx(a[1].energy, rel=1e-3)


def test_warnings_and_refusals(state):
    shell, s, ct = state
    st = state_from_solver(s)
    # no group for this contact in a file with contact data: its default rule, with a warning
    st2 = state_from_solver(s)
    d = st2.contact.pop('UP-LOW')
    st2.contact = {'A-B': dict(d, node_id=d['node_id'][:1] * 0, gap=d['gap'][:1], force=d['force'][:1],
                               normal=d['normal'][:1])}
    st2.contact['A-B'].pop('main_element', None)
    st2.contact_attrs = {'A-B': dict(secondary='A', main='B')}
    with pytest.warns(UserWarning, match='initial penetrations'):
        _start(shell, st2)
    # inacti = 5 asked for by the user, no contact data
    with pytest.warns(UserWarning, match='inacti = 5'):
        _start(shell, st, v2=False, inacti=5)
    with pytest.raises(NotImplementedError, match='istf = 7'):
        _start(shell, st, istf=7)
    if not shell:       # solid faces: a stiffer penalty needs the stiffness history of the law
        with pytest.raises(NotImplementedError, match='penetration_jump'):
            _start(shell, st, kseg=10 * K0, penetration_jump=False)
    # two groups with forces on the same nodes of one pass
    st3 = state_from_solver(s)
    st3.contact['X'] = {k: v for k, v in st3.contact['UP-LOW'].items()}
    st3.contact_attrs['X'] = dict(st3.contact_attrs['UP-LOW'])
    with pytest.warns(UserWarning, match='smaller forces'):
        _start(shell, st3)
    # matching by the surface names (either order) and by the nodes
    m, c2, _, upper = pressed(shell=shell)
    at = dict(secondary='LOW', main='UP')
    assert ho._match_contact(m.contacts, 'Y', at, np.array([], np.int64)) is c2
    assert ho._match_contact(m.contacts, 'Y', {}, np.unique(c2.surf1.segs_np)) is c2
    assert ho._match_contact(m.contacts, 'Y', {}, np.array([0, 1])) is None


def test_without_handover_unchanged(state):
    r"""Outside a hand-over the initial penetrations stay ignored at ``t = 0``"""
    shell, s, ct = state
    m, c, lower, upper = pressed(shell=shell, gap0=-0.01, load=0.)
    s2 = CrashSolver(m)
    assert float(c.passes[0].p0.max()) == pytest.approx(0.01, rel=1e-6)
