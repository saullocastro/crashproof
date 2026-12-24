r"""Hand-over of a preloaded state through a Type25 contact (torch and compiled, CPU; compiled, CUDA).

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
#: torch contact, compiled contact (torch elements), compiled contact and elements on the GPU
FUSED = [False, True, pytest.param('cuda', marks=pytest.mark.skipif(not torch.cuda.is_available(),
                                                                    reason='no CUDA device'))]


def _compile(m, fused):
    r"""Compiled contact (and, for ``'cuda'``, elements); returns the solver of the model"""
    if fused:
        assert pytest.importorskip('crashproof.explicit.fused_contact').fuse_contacts(m)
    if fused == 'cuda':
        from crashproof.explicit.fused_shell import fuse_model
        assert fuse_model(m) == len(m.blocks)
    return CrashSolver(m, device='cuda' if fused == 'cuda' else 'cpu')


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
    coordinate and length of the upper block"""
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
    return _compile(m, fused), m.contacts[0], hook, upper


def _balance(s):
    return s.E['ALLKE'] + s.E['ALLIE'] + s.E['ALLCT'] - s.E['ALLWK']


def test_export_two_passes(state, tmp_path):
    r"""The exported contact data has one group per TYPE25 pass, and their forces sum to the applied
    load `F` (1e-4 relative).

    Nodes with a force are exactly those with a negative gap. The forces are unchanged after writing
    and reading the file."""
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


@pytest.mark.parametrize('fused', FUSED)
def test_v1_own_penetrations_hold(state, fused):
    r"""Same penalty, no contact data: the penetrations of the state are the clamping. The forces
    differ from those of the state by 1e-5 F: its pairs have 0.9995 to 1 times the penalty
    stiffness, from the penetration-jump law during the loading"""
    shell, s, ct = state
    st = state_from_solver(s, contact=False)
    s2, c2, hook, upper = _start(shell, st, fused)
    assert torch.allclose(s2.fcont.cpu(), s.fcont, rtol=0, atol=1e-4 * F)
    assert hook.report['contact'][0]['own_penetrations'] and hook.report['contact'][0]['penetrating'] > 0
    s2.run()
    assert s2.E['ALLKE'] < REST * s2.E['ALLIE']


@pytest.mark.parametrize('fused', FUSED)
@pytest.mark.parametrize('kfac', [0.1, 1., 5.])
def test_v2_forces_hold_with_another_penalty(state, kfac, fused):
    r"""With the contact data the forces of the file act at `t = 0` for 0.1, 1 and 5 times the
    penalty stiffness (1e-8 `F`), and the model stays at rest.

    The kinetic energy stays below ``REST`` times the internal energy and the energy balance holds
    to 1e-6. Without the contact data and with another penalty, the contact force is wrong by more
    than 30 %."""
    shell, s, ct = state
    st = state_from_solver(s)
    s2, c2, hook, upper = _start(shell, st, fused, kseg=K0 * kfac)
    assert torch.allclose(s2.fcont.cpu(), s.fcont, rtol=0, atol=1e-8 * F)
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


@pytest.mark.parametrize('fused', FUSED)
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
    np.testing.assert_allclose(s2.fcont[upper, 2].cpu().numpy(), f[upper], atol=1e-8 * F)
    assert any(r.get('zero_force', 0) > 0 for r in hook.report['contact'])


@pytest.mark.parametrize('fused', FUSED)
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
    s2 = _compile(m, fused)
    e0, emax, on = _balance(s2), 0., []
    while s2.t < m.T:
        s2.step()
        emax = max(emax, abs(_balance(s2) - e0))
        on.append(m.contacts[0].npairs > 0)
    on = np.array(on)
    assert (~on).any() and on[np.argmin(on):].any()          # opened and closed again
    assert emax < 0.02 * e0


@pytest.mark.parametrize('fused', FUSED)
def test_nodes_beside_a_solid_face(fused):
    r"""Nodes of the lower block 0.45 mm beside the upper one, below the plane of its solid face: they
    are not in contact (until 2026-12 Type25 took them for penetrating by 0.45 mm). A force on them in
    a file of that time is reported as lost"""
    size = (0.45, 3.)
    m, ct, lower, upper = pressed(size=size, T=8e-5)
    add_damping(m, RayleighDamping(alpha=1e6))
    s = CrashSolver(m)
    s.run()
    p = ct.passes[1]
    x = s.X0[p.sec, 0]
    side = (x - 0.45).abs() > 3.
    beside = (s.X0[p.sec, :2] < 0.44).any(1) | (s.X0[p.sec, :2] > 3.46).any(1)
    assert int(beside.sum()) == 16 and not bool((p.pold[beside] > 0).any()) and not bool(side.all())
    assert int((p.pold[~beside] > 0).sum()) == 9
    st = state_from_solver(s)
    s2, c2, hook, _ = _start(False, st, fused, kseg=5 * K0, size=size)
    assert torch.allclose(s2.fcont.cpu(), s.fcont, rtol=0, atol=1e-8 * F)
    s2.run()
    assert s2.E['ALLKE'] < REST * s2.E['ALLIE']
    # an old file: a force on the node at (0, 1), beside the upper block
    d = st.contact['LOW-UP']
    old = int(p.sec[beside & (s.X0[p.sec, 0] == 0.) & (s.X0[p.sec, 1] == 1.)][0])
    keep = d['node_id'] != old
    st.contact['LOW-UP'] = {k: np.r_[np.asarray(v)[keep], np.asarray(v)[:1]] for k, v in d.items() if k != 'main_element'}
    st.contact['LOW-UP']['node_id'][-1], st.contact['LOW-UP']['gap'][-1] = old, -0.45
    st.contact['LOW-UP']['force'][-1] = 3.
    hook = _start(False, st, fused, size=size)[2]
    assert sum(r.get('lost_force', 0.) for r in hook.report['contact']) == pytest.approx(3.)


@pytest.mark.parametrize('fused', FUSED)
@pytest.mark.parametrize('jump', [True, False])
@pytest.mark.parametrize('size', [(0.45, 3.), (0.6, 2.8), (1., 2.)], ids=['side nodes', 'inside', 'flush'])
def test_energy_balance_of_pressed_blocks(size, jump, fused):
    r"""The load applied suddenly (no hand-over): kinetic + strain + contact energy equal to the work

    The error is of second order in the increment (at most 1.0e-3, 2.5e-4 and 5.8e-5 of the work at the
    factors 0.3, 0.15 and 0.075): below 2e-3."""
    m, ct, _, _ = pressed(size=size, penetration_jump=jump, T=1.)
    m.dt_factor = 0.3
    s = _compile(m, fused)
    w = b = 0.
    for _ in range(200):
        s.step()
        w, b = max(w, abs(s.E['ALLWK'])), max(b, abs(_balance(s)))
    assert w > 0. and b < 2e-3 * w


def test_compiled_equals_torch(state):
    r"""Same start, and the same motion to round-off over the first 10 increments, for the compiled
    and the torch contact.

    Later round-off decides ties (the node at the centre of the symmetric model changes the
    sub-triangle of its segment; the penetration-jump law has no tolerance on solid faces, whose
    gap is zero), so after 100 increments only the forces (1e-3 `F`) and the contact energy (1e-3
    relative) are compared."""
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
    r"""Hand-over cases that warn or raise, and the matching of a contact group to a contact.

    Warnings: no group for the contact, ``inacti = 5`` without contact data, two groups on the same
    nodes. Errors: ``istf = 7``, and a stiffer penalty on solid faces without the penetration-jump
    law. Groups are matched by surface names in either order or by nodes."""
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


@pytest.mark.parametrize('fused', FUSED)
def test_one_sided_option(state, fused):
    r"""``one_sided=True`` equals the first pass of the contact with both passes (the second one switched
    off after the setup): bit for bit on solid faces, to round-off on shells (there the second pass has
    forces of 1e-11 N at t = 0); a file of the other side is refused"""
    shell, s, ct = state
    st = state_from_solver(s)
    low = st.contact.pop('LOW-UP')
    d = st.contact['UP-LOW']
    d['force'] = np.where(d['force'] > 0, F / (d['force'] > 0).sum(), 0.)
    out = []
    for one in (True, False):
        m, c2, _, upper = pressed(shell=shell, load=0.2 * F, one_sided=one, fric=0.2)
        hook = apply_state(m, st)
        s2 = _compile(m, fused)
        c2 = m.contacts[0]
        assert len(c2.passes) == (1 if one else 2)
        assert float(s2.fcont[upper, 2].sum()) == pytest.approx(F, rel=1e-6)
        if one:
            assert [r['pair'] for r in hook.report['contact']] == ['UP-LOW']
        else:
            c2.passes[1].off[:] = True
        for _ in range(60):
            s2.step()
        out.append((s2.u.clone(), s2.fcont.clone(), s2.E['ALLCT'], c2.efric))
    a, b = out
    if fused == 'cuda' or shell:
        assert torch.allclose(a[0], b[0], rtol=0, atol=1e-10 * float(b[0].abs().max()))
        assert torch.allclose(a[1], b[1], rtol=0, atol=1e-9 * F)
    else:
        assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    assert a[2] == pytest.approx(b[2], rel=1e-9) and a[3] == pytest.approx(b[3], rel=1e-9)
    st.contact = {'LOW-UP': low}
    st.contact_attrs = {'LOW-UP': dict(secondary='LOW', main='UP')}
    m, *_ = pressed(shell=shell, one_sided=True)
    apply_state(m, st)
    with pytest.raises(ValueError, match='exchange surf1 and surf2'):
        _compile(m, fused)


def test_one_sided_needs_two_surfaces():
    r"""``one_sided=True`` with a single surface (self-contact) raises ``ValueError``."""
    with pytest.raises(ValueError, match='one_sided'):
        Type25(Surface(np.array([[0, 1, 2, 3]]), thick=0.1, kseg=1.), one_sided=True)
