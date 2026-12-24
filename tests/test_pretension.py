r"""Bolt pretension sections and the hand-over of a preloaded state (CPU)"""
import math

import numpy as np
import pytest
import torch

from crashproof.explicit.model import CrashModel, Prescribed, Amplitude
from crashproof.explicit.beam import Beam
from crashproof.explicit.hex8r import Hex8R, ElasticSolid
from crashproof.explicit.solver import CrashSolver
from crashproof.explicit.damping import RayleighDamping, add_damping
from crashproof.explicit.pretension import (ElementCut, SurfaceCut, FastenerCut,
                                            PretensionSection, add_pretension)
from crashproof.explicit.handover import (apply_state, read_state, state_from_solver,
                                          write_state, abaqus_shell_axes)

E, NU, RHO = 210000., 0.3, 7.85e-9
D = 8.
A = math.pi * D * D / 4
I = math.pi * D ** 4 / 64


def beam_bolt(ne=4, L=20., F=1e4, t_lock=1e-4, T=2e-4, **kw):
    X = np.zeros((ne + 1, 3))
    X[:, 2] = np.linspace(0, L, ne + 1)
    conn = np.c_[np.arange(ne), np.arange(1, ne + 1)]
    blk = Beam(conn, A, I, I, 2 * I, E, NU, RHO)
    m = CrashModel(X, rot=np.ones(ne + 1, bool), blocks=[blk], T=T)
    m.prescribed.append(Prescribed(np.array([0, ne]), (0, 1, 2, 3, 4, 5)))
    kw.setdefault('damping_ratio', 0.7)
    sec = PretensionSection(ElementCut(blk, 1), force=F, t_lock=t_lock, **kw)
    add_pretension(m, sec)
    return m, blk, sec


def solid_bolt(F=1e4, t_lock=1.5e-4, T=2.5e-4, nx=2, nz=8, a=10., H=40.):
    xs = np.linspace(-a / 2, a / 2, nx + 1)
    zs = np.linspace(0, H, nz + 1)
    X = np.array([[x, y, z] for z in zs for y in xs for x in xs])
    idx = lambda i, j, k: k * (nx + 1) ** 2 + j * (nx + 1) + i
    conn = [[idx(i, j, k), idx(i + 1, j, k), idx(i + 1, j + 1, k), idx(i, j + 1, k),
             idx(i, j, k + 1), idx(i + 1, j, k + 1), idx(i + 1, j + 1, k + 1), idx(i, j + 1, k + 1)]
            for k in range(nz) for j in range(nx) for i in range(nx)]
    blk = Hex8R(conn, ElasticSolid(E, NU, RHO), hourglass='physical')
    m = CrashModel(X, blocks=[blk], T=T)
    ends = np.nonzero((X[:, 2] < 1e-9) | (X[:, 2] > H - 1e-9))[0]
    m.prescribed.append(Prescribed(ends, (0, 1, 2)))
    cut = np.nonzero(np.abs(X[:, 2] - H / 2) < 1e-9)[0]
    sec = PretensionSection(SurfaceCut(cut, normal=(0, 0, 1)), force=F, t_lock=t_lock,
                            damping_ratio=0.5)
    add_damping(m, RayleighDamping(alpha=1e5, tstop=t_lock))
    add_pretension(m, sec)
    return m, blk, sec


def run(m):
    s = CrashSolver(m)
    s.run()
    return s


# ------------------------------------------------------------------------------------------
def test_beam_preload_lock_energy():
    r"""Beam bolt held at both ends, preloaded by a force and locked: closed form

    Force `F` in every element, shortening `F L/(E A)` and internal energy `F \delta/2`, all to the strain
    `F/(E A) = 9.5e-4` (the change of the lengths, which the closed form leaves out). Internal plus kinetic energy equal the
    work of the adjustment (1e-6)."""
    F, L = 1e4, 20.
    m, blk, sec = beam_bolt(F=F, L=L)
    assert len(m.X0) == 6 and blk.conn[1, 1] == 5          # ghost node of the cut
    s = run(m)
    # both ends held: delta = F L / (E A), every element carries F; to the strain
    strain = F / (E * A)
    assert sec.T[0].item() == pytest.approx(F, rel=strain)
    assert sec.delta[0].item() == pytest.approx(F * L / (E * A), rel=strain)
    assert torch.allclose(blk.F[:, 0], torch.full((4,), F, dtype=torch.float64), rtol=strain)
    assert sec.t_locked == pytest.approx(1e-4, rel=1e-2)
    assert math.isnan(sec.F[0].item())
    # energy: ALLIE = ALLWK (work of the adjustment, int T d delta = F delta / 2)
    assert s.E['ALLIE'] == pytest.approx(0.5 * F * sec.delta[0].item(), rel=strain)
    assert s.E['ALLIE'] + s.E['ALLKE'] == pytest.approx(s.E['ALLWK'], rel=1e-6)


def test_beam_locked_length_carries_load():
    r"""After the lock the bolt is an ordinary part: pulling an end changes its force by
    EA du / L (a free adjustment would keep F), to the total strain F / (E A) + du / L"""
    F, L = 1e4, 20.
    m, blk, sec = beam_bolt(F=F, L=L, T=4e-4)
    m.prescribed[0] = Prescribed(np.array([0]), (0, 1, 2, 3, 4, 5))
    du = 0.01
    m.prescribed.append(Prescribed(np.array([4]), (0, 1, 3, 4, 5)))
    m.prescribed.append(Prescribed(np.array([4]), (2,), 'displacement', du,
                                   Amplitude('table', t=np.array([0., 2e-4, 3e-4]),
                                             f=np.array([0., 0., 1.]))))
    add_damping(m, RayleighDamping(alpha=2e5))
    s = run(m)
    assert sec.T[0].item() == pytest.approx(F + E * A * du / L, rel=F / (E * A) + du / L)


def test_adjust_mode_and_hand_off_of_force():
    r"""``mode='adjust'``: prescribed shortening gives the force E A delta / L, to the strain delta / L"""
    L, d = 20., 0.01
    m, blk, sec = beam_bolt(L=L, F=0., mode='adjust', adjust=d, t_lock=1e-4,
                            amplitude=Amplitude('smooth', T=5e-5), damping_ratio=0.)
    add_damping(m, RayleighDamping(alpha=2e5))
    s = run(m)
    assert sec.delta[0].item() == pytest.approx(d, rel=1e-12)
    assert sec.T[0].item() == pytest.approx(E * A * d / L, rel=d / L)


def test_solid_surface_cut():
    r"""Pretension section through a column of bricks: force and mean axial stress `F/a^2`, to the strain `F/(E a^2)`

    The cut makes one ghost per node of the section (9). Internal plus kinetic energy equal the
    external work to 2e-3."""
    F, a = 1e4, 10.
    m, blk, sec = solid_bolt(F=F, a=a)
    s = run(m)
    assert len(sec.g) == 9
    assert sec.T[0].item() == pytest.approx(F, rel=F / (E * a * a))
    assert blk.sig[:, 2].mean().item() == pytest.approx(F / a / a, rel=F / (E * a * a))
    assert s.E['ALLIE'] + s.E['ALLKE'] == pytest.approx(s.E['ALLWK'], rel=2e-3)


def test_surface_cut_side_from_centroids():
    r"""Without ``elements`` the underlying elements are those below the plane (normal +z)"""
    m, blk, sec = solid_bolt()
    ghosts = set(sec.cut.ghosts.tolist())
    rows = [r for r in range(blk.ne) if set(blk.conn[r].tolist()) & ghosts]
    assert len(rows) == 4
    zc = m.X0[blk.conn[rows]].mean(1)[:, 2]
    assert np.all(zc < 20.)


def test_fastener_cut():
    r"""A connector between two held plates: the adjustment stretches it to F / kn; the work of
    the adjustment is in the connector's internal energy and in ALLWK"""
    from crashproof.explicit.fastener import Fasteners, FastenerLaw
    from crashproof.explicit.shell4 import Shell4
    from crashproof.explicit.plane_stress import ElasticPlaneStress
    n = 3
    xs = np.linspace(0, 10, n)
    P = np.array([[x, y, 0.] for y in xs for x in xs])
    X = np.r_[P, P + [0, 0, 0.5]]
    q = lambda o: [[o + j * n + i, o + j * n + i + 1, o + (j + 1) * n + i + 1, o + (j + 1) * n + i]
                   for j in range(n - 1) for i in range(n - 1)]
    c0, c1 = np.array(q(0)), np.array(q(n * n))
    sh = Shell4(np.r_[c0, c1], 0.5, ElasticPlaneStress(E, NU, RHO))
    kn = 1e5
    fb = Fasteners([[5., 5., 0.25]], [c0, c1], FastenerLaw(kn=kn, ks=kn))
    m = CrashModel(X, rot=np.ones(len(X), bool), blocks=[sh, fb], T=3e-4)
    m.prescribed.append(Prescribed(np.arange(2 * n * n), (0, 1, 2, 3, 4, 5)))
    F = 50.
    sec = PretensionSection(FastenerCut(fb, 0), force=F, t_lock=2e-4, damping_ratio=1.)
    add_pretension(m, sec)
    s = run(m)
    assert sec.T[0].item() == pytest.approx(F, rel=1e-6)
    assert fb.f[0, 2].item() == pytest.approx(F, rel=1e-6)
    assert sec.delta[0].item() == pytest.approx(F / kn, rel=1e-6)
    assert fb.eint.sum().item() == pytest.approx(0.5 * F * F / kn, rel=1e-3)
    assert s.E['ALLWK'] == pytest.approx(s.E['ALLIE'], rel=1e-3)


def test_agent_output_probes(tmp_path):
    r""":class:`AgentOutput` writes the force and the adjustment of a section to ``history.h5``

    The last force is the preload to 2e-3. Force and
    adjustment carry the units of the run."""
    from crashproof.explicit.agent_output import AgentOutput
    import h5py
    m, blk, sec = beam_bolt(T=1.2e-4)
    s = CrashSolver(m)
    out = AgentOutput(s, tmp_path / 'run', hist_every=20, units=('t', 'mm', 's'))
    out.run()
    with h5py.File(tmp_path / 'run' / 'history.h5', 'r') as f:
        assert 'pretension0_force' in f and 'pretension0_delta' in f
        assert f['pretension0_force'][-1] == pytest.approx(1e4, rel=2e-3)
        for k, unit in (('force', 'N'), ('delta', 'mm')):
            assert f['pretension0_' + k].attrs['units'] == unit, k


def test_errors():
    r"""Errors: a second ``attach``, prescribed dofs at a section node, an unknown mode"""
    m, blk, sec = beam_bolt()
    with pytest.raises(RuntimeError):
        sec.attach(m)
    # a section node with a prescribed dof
    X = np.array([[0, 0, 0], [0, 0, 1.]])
    b = Beam([[0, 1]], A, I, I, 2 * I, E, NU, RHO)
    m2 = CrashModel(X, rot=np.ones(2, bool), blocks=[b])
    m2.prescribed.append(Prescribed(np.array([0, 1]), (0, 1, 2)))
    add_pretension(m2, PretensionSection(ElementCut(b, 0), force=1.))
    with pytest.raises(ValueError):
        CrashSolver(m2)
    with pytest.raises(ValueError):
        PretensionSection(ElementCut(b, 0), mode='bogus')


# ------------------------------------------------------------------------------------------
def _beam_state(tmp_path, ext):
    m, blk, sec = beam_bolt(T=3e-4)
    add_damping(m, RayleighDamping(alpha=2e5))
    s = run(m)
    assert s.E['ALLKE'] < 1e-12 * s.E['ALLIE']            # a static preloaded state
    st = state_from_solver(s)
    p = tmp_path / ('state' + ext)
    write_state(p, st)
    return st, read_state(p), sec


@pytest.mark.parametrize('ext', ['.h5', '.npz'])
def test_state_round_trip_beam_at_rest(tmp_path, ext):
    r"""Preloaded beam bolt -> state file -> new model started from it, locked: stays at rest"""
    st0, st, sec0 = _beam_state(tmp_path, ext)
    assert np.allclose(st.nodes['u'], st0.nodes['u'])
    assert 'pretension0' in st.pretension
    ne, L = 4, 20.
    X = np.zeros((ne + 1, 3))
    X[:, 2] = np.linspace(0, L, ne + 1)
    blk = Beam(np.c_[np.arange(ne), np.arange(1, ne + 1)], A, I, I, 2 * I, E, NU, RHO)
    m = CrashModel(X, rot=np.ones(ne + 1, bool), blocks=[blk], T=2e-4)
    m.prescribed.append(Prescribed(np.array([0, ne]), (0, 1, 2, 3, 4, 5)))
    hook = apply_state(m, st)
    d0 = st.pretension['pretension0']['delta']
    sec = PretensionSection(ElementCut(blk, 1), mode='locked', delta0=d0, name='bolt')
    add_pretension(m, sec)
    s = CrashSolver(m)
    assert hook.report == {'beam': 4}
    F0 = sec.T[0].item()
    assert F0 == pytest.approx(1e4, rel=2e-3)
    assert s.a.abs().max().item() < 1e-6 * 1e4 / (RHO * A * 5.)
    E0 = s.E['ALLIE']
    s.run()
    assert s.E['ALLKE'] < 1e-9 * E0
    assert sec.T[0].item() == pytest.approx(F0, rel=1e-9)
    assert torch.allclose(blk.F[:, 0], torch.full((4,), F0, dtype=torch.float64), rtol=1e-9)


def test_state_round_trip_solid_at_rest(tmp_path):
    r"""Preloaded brick column written to a file and started again in a new model: it stays at rest

    The section force is recovered to 1e-6 and kept to 2e-5; the kinetic energy stays below 1e-8 of
    the internal energy."""
    m, blk, sec = solid_bolt(T=4e-4)
    m.walls[1].tstop = 1e30                               # damped to rest
    s = run(m)
    assert s.E['ALLKE'] < 1e-10 * s.E['ALLIE']
    st = state_from_solver(s)
    write_state(tmp_path / 's.h5', st)
    st = read_state(tmp_path / 's.h5')
    # fresh model of the same mesh
    nx, nz, a, H = 2, 8, 10., 40.
    xs = np.linspace(-a / 2, a / 2, nx + 1)
    zs = np.linspace(0, H, nz + 1)
    X = np.array([[x, y, z] for z in zs for y in xs for x in xs])
    idx = lambda i, j, k: k * (nx + 1) ** 2 + j * (nx + 1) + i
    conn = [[idx(i, j, k), idx(i + 1, j, k), idx(i + 1, j + 1, k), idx(i, j + 1, k),
             idx(i, j, k + 1), idx(i + 1, j, k + 1), idx(i + 1, j + 1, k + 1), idx(i, j + 1, k + 1)]
            for k in range(nz) for j in range(nx) for i in range(nx)]
    b = Hex8R(conn, ElasticSolid(E, NU, RHO), hourglass='physical')
    mm = CrashModel(X, blocks=[b], T=1e-4)
    ends = np.nonzero((X[:, 2] < 1e-9) | (X[:, 2] > H - 1e-9))[0]
    mm.prescribed.append(Prescribed(ends, (0, 1, 2)))
    apply_state(mm, st)
    cut = np.nonzero(np.abs(X[:, 2] - H / 2) < 1e-9)[0]
    sec2 = PretensionSection(SurfaceCut(cut, normal=(0, 0, 1)), mode='locked',
                             delta0=st.pretension['pretension0']['delta'])
    add_pretension(mm, sec2)
    s2 = CrashSolver(mm)
    F0 = sec2.T[0].item()
    assert F0 == pytest.approx(st.pretension['pretension0']['force'][0], rel=1e-6)
    E0 = s2.E['ALLIE']
    s2.run()
    assert s2.E['ALLKE'] < 1e-8 * E0
    assert sec2.T[0].item() == pytest.approx(F0, rel=2e-5)


def test_abaqus_shell_axes():
    r"""Local shell axes of Abaqus for two unit squares, against hand values

    Normal along `Z`: the global axes. Normal along `X`: the 1-axis is the global `Z`."""
    xe = torch.tensor([[[0., 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]],
                       [[0., 0, 0], [0, 1, 0], [0, 1, 1], [0, 0, 1]]], dtype=torch.float64)
    R = abaqus_shell_axes(xe)
    assert torch.allclose(R[0], torch.eye(3, dtype=torch.float64))
    # normal along X: 1-axis is the projection of global Z
    assert torch.allclose(R[1, 0], torch.tensor([0., 0, 1], dtype=torch.float64))


def test_beam_cycle0_no_damping_blowup():
    r"""Cycle 0 of an initial state (``initial_accelerations``, dt = 1e-300) on a tilted beam
    with a stored axial force: the round-off of the position-based increments must not be
    divided by 1e-300 in the beam damping (it gave 1e278 N in the lap-joint hand-over)"""
    e = np.array([-1.2e-4, 3e-13, 1.])
    e /= np.linalg.norm(e)
    X = np.outer(np.arange(5) * 1.5, e) + np.array([0.3, 0.7, -3.])
    blk = Beam(np.c_[np.arange(4), np.arange(1, 5)], A, I, I, 2 * I, E, NU, RHO,
               yaxis=np.tile([1., 0., 0.], (4, 1)))
    m = CrashModel(X, rot=np.ones(5, bool), blocks=[blk], T=1e-6)
    s = CrashSolver(m)
    blk.F = torch.tensor([[1e4, 0., 0.]] * 4, dtype=torch.float64)
    s.fint.zero_()
    s.mint.zero_()
    blk.forces(s, 1e-300)
    f = s.fint
    assert torch.isfinite(f).all() and torch.isfinite(s.mint).all()
    assert f.norm(dim=1).max().item() == pytest.approx(1e4, rel=1e-6)
    assert f[1:4].norm(dim=1).max().item() < 1e-6 * 1e4      # balanced interior nodes
    assert s.mint.abs().max().item() < 1e-3


# ------------------------------------------------------------------------------------------
def _beam_on_plate(F=1e4, gap=0.5, T=3e-4):
    r"""Beam (axis z, bottom clamped) whose top node is pushed by ``F`` into a fixed plate above
    it (Type7 contact): the plate carries the load through the contact penetration"""
    from crashproof.explicit.contact import Surface, Type7
    from crashproof.explicit.model import Load
    ne, L = 4, 20.
    X = np.zeros((ne + 1 + 4, 3))
    X[:ne + 1, 2] = np.linspace(0, L, ne + 1)
    X[ne + 1:] = [[-5., -5., L + gap], [5., -5., L + gap], [5., 5., L + gap], [-5., 5., L + gap]]
    blk = Beam(np.c_[np.arange(ne), np.arange(1, ne + 1)], A, I, I, 2 * I, E, NU, RHO)
    rot = np.zeros(len(X), bool)
    rot[:ne + 1] = True
    plate = Surface(np.array([[ne + 1, ne + 2, ne + 3, ne + 4]]), thick=0., kseg=E * 1.)
    ct = Type7([ne], plate, gap_min=gap, vis_s=0.)
    m = CrashModel(X, rot=rot, blocks=[blk], contacts=[ct], T=T,
                   loads=[Load(np.array([ne]), 2, F)],
                   added_mass=np.r_[np.zeros(ne + 1), np.full(4, 1e-5)])
    m.prescribed.append(Prescribed(np.array([0]), (0, 1, 2, 3, 4, 5)))
    m.prescribed.append(Prescribed(np.arange(ne + 1, ne + 5), (0, 1, 2)))
    m.prescribed.append(Prescribed(np.array([ne]), (0, 1, 3, 4, 5)))
    return m, blk, ct


def test_state_round_trip_contact_at_rest(tmp_path):
    r"""A state that holds a load through a penalty contact restarts at rest: the contact forces
    are evaluated at t = 0 (``initial_accelerations``); before, the top node started with the
    whole contact force as an unbalanced force"""
    m, blk, ct = _beam_on_plate()
    add_damping(m, RayleighDamping(alpha=2e5))
    s = run(m)
    assert s.E['ALLKE'] < 1e-12 * s.E['ALLIE']
    fc = float(s.fcont[4, 2])
    assert fc < -0.1e4                                     # the plate carries a share of the load
    st = state_from_solver(s)
    write_state(tmp_path / 's.h5', st)
    st = read_state(tmp_path / 's.h5')
    m2, blk2, ct2 = _beam_on_plate(T=2e-4)
    apply_state(m2, st, contact=False)     # as a version 1 file (v2: tests/test_handover_v2.py)
    s2 = CrashSolver(m2)
    assert float(s2.fcont[4, 2]) == pytest.approx(fc, rel=1e-9)
    assert ct2.energy == 0. and ct2.impulse_n.abs().max().item() == 0.
    E0 = s2.E['ALLIE']
    s2.run()
    assert s2.E['ALLKE'] < 1e-9 * E0
    assert blk2.F[0, 0].item() == pytest.approx(blk.F[0, 0].item(), rel=1e-6)
