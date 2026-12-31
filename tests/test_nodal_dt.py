r"""Nodal time step of OpenRadioss with contact interfaces (:mod:`crashproof.explicit.nodal_dt`)

Reference: the OpenRadioss runs of ``verif/crash/nodal_dt`` (decks, ``TIME STEP`` of the T01
file at t = 0, cycle-0 line of the engine listing and the starter's nodal estimates in
``or_dt.txt``).
"""
import csv
import math
import os
import warnings

import numpy as np
import pytest
import torch

from crashproof.explicit.from_radioss import model_from_radioss
from crashproof.explicit.solver import CrashSolver

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(ROOT, 'verif', 'crash', 'nodal_dt', 'runs')
CASES = ['qeph_uniform', 'qeph_nu045', 'qeph_noint', 'qeph_graded', 'qeph_rbody', 'ish1_uniform', 'ish1_rbody']


def _model(case, **kw):
    d = os.path.join(RUNS, case)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return model_from_radioss(os.path.join(d, case.upper() + '_0000.rad'),
                                  os.path.join(d, case.upper() + '_0001.rad'), **kw)


def _or(case):
    d = os.path.join(RUNS, case)
    with open(os.path.join(d, case.upper() + 'T01.csv')) as f:
        r = csv.reader(f)
        head = next(r)
        row = next(r)
    dt = float(row[head.index('TIME STEP')])
    lines = [x for x in open(os.path.join(d, 'or_dt.txt')).read().splitlines() if not x.startswith('#')]
    cyc = lines[0].split()
    est = {int(a): float(b) for a, b in (x.split() for x in lines[1:])}
    return dt, cyc[3], int(cyc[4]), est


@pytest.mark.parametrize('case', CASES)
def test_initial_time_step_against_openradioss(case):
    r"""Initial increment and the kind of entity that sets it (``NODE`` / ``SHELL``) as the engine
    of OpenRadioss; the T01 file has seven digits"""
    dt_or, kind, ident, _ = _or(case)
    m = _model(case)
    assert m.dt_nodal == (None if case == 'qeph_noint' else 'interface')
    s = CrashSolver(m)
    assert abs(s.dt / dt_or - 1.) < 2e-6, (s.dt, dt_or)
    dt_el = m.dt_factor * s.dt_elem
    if kind == 'NODE':
        assert s.dt < dt_el * (1. - 1e-3)
        # the node OpenRadioss names (node i has the identifier i + 1; ties on uniform meshes)
        mains = [r.master for r in m.rigid]
        if ident - 1 in mains:
            assert s.nodal_dt.node == ident - 1
        else:
            k = s.nodal_dt.stiffness(s, [b.stable_dt() for b in m.blocks])
            dtn = math.sqrt(2. * float(s.mass[ident - 1]) / float(k[ident - 1]))
            assert abs(dtn / s.nodal_dt.dt_node - 1.) < 1e-12
    else:
        assert abs(s.dt / dt_el - 1.) < 1e-12
        assert s.nodal_dt is None or m.dt_factor * s.nodal_dt.dt_node >= s.dt * (1. - 1e-12)


def test_qeph_element_stiffness_is_additive():
    r"""Graded QEPH mesh: `\sqrt{2 m_i / k_i}` with `k_i = \sum_e 2 m_{e,i} / ((1 - \nu^2)
    \Delta t_e^2)` equals the starter's nodal estimate of every node"""
    _, _, _, est = _or('qeph_graded')
    m = _model('qeph_graded')
    s = CrashSolver(m)
    k = s.nodal_dt.stiffness(s, [b.stable_dt() for b in m.blocks])
    dtn = torch.sqrt(2. * s.mass / k).numpy()
    assert len(est) == m.nn
    for nid, v in est.items():
        # 5e-14 with the element time steps of the starter listing; ours of QEPH agree to 3e-8
        assert abs(dtn[nid - 1] / v - 1.) < 1e-7, (nid, dtn[nid - 1], v)


def test_rigid_body_main_node():
    r"""Rigid body: ``sqrt(2 M / sum k_s)`` at the main node (secondaries not checked); the
    starter's estimate at the main node (rotational check) is not what the engine applies"""
    dt_or, kind, ident, est = _or('qeph_rbody')
    m = _model('qeph_rbody')
    s = CrashSolver(m)
    r = m.rigid[0]
    k = s.nodal_dt.stiffness(s, [b.stable_dt() for b in m.blocks])
    expect = math.sqrt(2. * r.M / float(k[torch.as_tensor(r.slaves)].sum()))
    assert abs(s.nodal_dt.dt_node / expect - 1.) < 1e-12
    assert s.nodal_dt.node == r.master and kind == 'NODE' and ident == r.master + 1
    assert est[ident] < 0.2 * s.nodal_dt.dt_node


def test_without_nodal_mode_the_element_time_step_stays():
    r"""With ``dt_nodal`` ``None`` the increment is the element time step times its factor, exactly"""
    m = _model('qeph_uniform')
    m.dt_nodal = None
    s = CrashSolver(m)
    assert s.nodal_dt is None
    assert s.dt == m.dt_factor * s.dt_elem
    s.step()
    assert s.dt == m.dt_factor * s.dt_elem


class _Stiff:
    r"""Contact stand-in that only reports a nodal stiffness"""

    def __init__(self, k):
        self.k = k

    def setup(self, solver):
        pass

    def forces(self, solver, dt):
        pass

    energy = 0.

    def nodal_stiffness(self):
        return self.k


def test_interface_stiffness_enters_and_is_recomputed():
    r"""`k^c_i` of the interfaces is added to the element part; the increment follows it at the
    next step (also on the current element time steps)"""
    m = _model('qeph_uniform')
    m.contacts = []
    s0 = CrashSolver(m)
    k0 = s0.nodal_dt.stiffness(s0, [b.stable_dt() for b in m.blocks])
    i = 7                                                  # interior node
    kc = torch.zeros(m.nn, dtype=torch.float64)
    kc[i] = 3. * float(k0[i])
    m.contacts = [_Stiff(kc)]
    s = CrashSolver(m)
    expect = math.sqrt(2. * float(s.mass[i]) / (4. * float(k0[i])))
    assert abs(s.nodal_dt.dt_node / expect - 1.) < 1e-12 and s.nodal_dt.node == i
    assert abs(s.dt / (m.dt_factor * expect) - 1.) < 1e-12
    kc[i] = 0.
    s.step()
    assert abs(s.dt / s0.dt - 1.) < 1e-12


def test_fused_qeph_block_gives_the_same_time_step():
    r"""The compiled QEPH block is a :class:`ShellQEPH`: same nodal time step"""
    fs = pytest.importorskip('crashproof.explicit.fused_shell')
    m0, m1 = _model('qeph_uniform'), _model('qeph_uniform')
    try:
        fs.fuse_model(m1)
        s1 = CrashSolver(m1)
    except Exception as e:                                # no compiler available
        pytest.skip('fused shells unavailable: %s' % e)
    s0 = CrashSolver(m0)
    assert type(m1.blocks[0]).__name__ == 'FusedShellQEPH'
    assert abs(s1.dt / s0.dt - 1.) < 1e-14
    for _ in range(3):
        s0.step()
        s1.step()
    assert abs(s1.dt / s0.dt - 1.) < 1e-12


def _tied_plates():
    r"""Two QEPH plates: the second one lies on the first (TYPE2 tie); an RBE2 and an RBE2 with free
    translations on edges of the first, an RBE3 on its other nodes. Returns the model and the hooks."""
    from test_tied import grid
    from crashproof.explicit.model import CrashModel
    from crashproof.explicit.plane_stress import ElasticPlaneStress
    from crashproof.explicit.rbe import RBE2, RBE3
    from crashproof.explicit.shell4 import ShellQEPH
    from crashproof.explicit.tied import TiedType2
    mat = ElasticPlaneStress(210., 0.3, 7.85e-6)
    X1, c1 = grid(0., 40., 8, 0., 40., 8, 0., 0)
    X2, c2 = grid(11., 29., 5, 12., 27., 4, 1., len(X1))
    n = len(X1) + len(X2)
    X = np.vstack((X1, X2, [[-3., 20., 0.], [43., 20., 0.], [20., 4., 6.]]))
    left, right = np.nonzero(X1[:, 0] < 1e-9)[0], np.nonzero(X1[:, 0] > 40. - 1e-9)[0]
    foot = np.nonzero((X1[:, 1] < 6.) & (X1[:, 0] > 8.) & (X1[:, 0] < 32.))[0]
    tie = TiedType2(np.arange(len(X1), n), c1, dsearch=3.)
    b2, free = RBE2(n, left), RBE2(n + 1, right, trarot='110001')
    b3 = RBE3(n + 2, [(1., foot[::2], '111000'), (0.4, foot[1::2], '111000')])
    m = CrashModel(X0=X, rot=np.ones(len(X), bool), blocks=[ShellQEPH(c1, 1., mat, N=3), ShellQEPH(c2, 0.8, mat, N=3)],
                   rigid=[tie, b2, free, b3], T=1., dt_nodal='interface')
    m.added_mass = np.zeros(len(X))
    m.added_mass[n:] = 1e-5
    return m, tie, b2, free, b3


def test_ties_rbe2_and_rbe3_in_the_nodal_time_step():
    r"""Nodal time step with a tie, RBE2 and RBE3 against sums over the nodes written out here

    The stiffness of a tied node and of the RBE3 reference node goes to the nodes that carry their
    mass, with the weights of the mass for the tie and those of the weighted least squares fit for the
    RBE3; an RBE2 counts with its whole mass and stiffness; dependent nodes with a free translation are
    also checked alone. The interface stiffness at an offset `d` adds `m k^c d^2 / I`. A random
    interface stiffness makes the tied nodes and the reference node take part. Equal to 1e-12
    (round-off), 1e-10 where the fit is solved."""
    kc = 200. * torch.rand(200, dtype=torch.float64, generator=torch.Generator().manual_seed(3))
    for scale in (0., 1., 50.):
        m, tie, b2, free, b3 = _tied_plates()
        m.contacts = [_Stiff(scale * kc[:m.nn])]
        s = CrashSolver(m)
        k = s.nodal_dt.stiffness(s, [b.stable_dt() for b in m.blocks]).tolist()
        total, mass = sum(k), s.mass.tolist()
        for q, i in enumerate(tie.sec.tolist()):
            for j, w in zip(tie.seg[q].tolist(), tie.H2[q].tolist()):
                k[j] += w * k[i]
            k[i] = 0.
        assert sum(k) == pytest.approx(total, rel=1e-12)            # the tie loses no stiffness
        # RBE3: u_r = sum_j T_j u_j, the value at the reference node of the rigid motion fitted to the u_j
        ids = sorted(b3.nodes_np)
        w = np.array([1. if q % 2 == 0 else 0.4 for q in range(len(ids))])
        d = m.X0[ids] - m.X0[b3.ref]
        G = np.zeros((len(ids), 3, 6))
        G[:, :, :3] = np.eye(3)
        for c in range(3):
            G[:, :, 3 + c] = np.cross(np.eye(3)[c], d)
        T = np.linalg.solve(np.einsum('j,jai,jab->ib', w, G, G), np.einsum('j,jai->jia', w, G))[:, :3]
        t = np.linalg.norm(T, 2, axis=(1, 2))
        w3 = t * np.linalg.eigvalsh(np.einsum('jab,jcb,j->ac', T, T, 1. / t))[-1]
        assert w3.sum() > 1.                                        # the reference node is off the centre
        ki = (scale * kc[:m.nn]).tolist()
        rot = [0.] * m.nn                                           # stiffness of the moments k^c d^2
        for q, i in enumerate(tie.sec.tolist()):
            for j, h in zip(tie.seg[q].tolist(), tie.H2[q].tolist()):
                rot[j] += h * ki[i] * float(tie.dist[q]) ** 2
                ki[j] += h * ki[i]
            ki[i] = 0.
        for x in (k, ki):
            for n, h in zip(ids, w3):
                x[n] += x[b3.ref] * h
            x[b3.ref] = 0.
        kin = s.nodal_dt.kin
        assert torch.allclose(kin.move(s.nodal_dt.stiffness(s, [b.stable_dt() for b in m.blocks]), m.rigid),
                              torch.tensor(k, dtype=torch.float64), rtol=1e-10, atol=0.)
        dt = {}
        for r in (b2, free):
            K = k[r.ind] + sum(k[i] for i in r.dep)
            K += r.M / r.I * (rot[r.ind] + sum(rot[i] + ki[i] * ((m.X0[i] - m.X0[r.ind]) ** 2).sum() for i in r.dep))
            dt[r.ind] = math.sqrt(2. * r.M / K)
        for i in range(m.nn):
            if i not in dt and i not in b2.dep and k[i] > 0.:
                dt[i] = math.sqrt(2. / (k[i] / mass[i] + rot[i] / float(s.Ir[i])))
        node = min(dt, key=dt.get)
        assert s.nodal_dt.dt_node == pytest.approx(dt[node], rel=1e-10)
        assert dt[s.nodal_dt.node] == pytest.approx(dt[node], rel=1e-10)
        assert s.dt == pytest.approx(m.dt_factor * min(dt[node], s.dt_elem), rel=1e-10)
        assert 0. < s.nodal_dt.dt_node
        s.step()


class _Mirror(_Stiff):
    r"""Springs `k` from ``nodes`` to a mirror image of the model that moves in antiphase: force `2 k u`,
    reported stiffness `k`, the least favourable motion for the nodal time step of a contact"""

    def __init__(self, nodes, k):
        self.nodes, self.ks = torch.as_tensor(nodes), k

    def setup(self, solver):
        self.k = torch.zeros(solver.nn, dtype=torch.float64)
        self.k[self.nodes] = self.ks

    def forces(self, solver, dt):
        solver.fcont.index_add_(0, self.nodes, -2. * self.ks * solver.u[self.nodes])


def _joined_plates(case, off, k):
    r"""Plate of 4 x 4 QEPH shells and a smaller one of 3 x 3 at the distance ``off``, joined by nothing, a tie,
    an RBE2 or an RBE3 (``case``); stiff springs ``k`` on the nodes that the element moves"""
    from test_tied import grid
    from crashproof.explicit.model import CrashModel
    from crashproof.explicit.plane_stress import ElasticPlaneStress
    from crashproof.explicit.rbe import RBE2, RBE3
    from crashproof.explicit.shell4 import ShellQEPH
    from crashproof.explicit.tied import TiedType2
    mat = ElasticPlaneStress(210., 0.3, 7.85e-6)
    X1, c1 = grid(0., 20., 4, 0., 20., 4, 0., 0)
    X2, c2 = grid(6., 14., 3, 6., 14., 3, off, len(X1))
    X, sec = np.vstack((X1, X2)), np.arange(len(X1), len(X1) + len(X2))
    n, on, rigid, extra = len(X), sec, [], 0.
    if case == 'tie':
        rigid = [TiedType2(sec, c1, dsearch=off + 2.)]
    elif case == 'rbe2':
        X, on, rigid, extra = np.vstack((X, X2.mean(0))), sec[:1], [RBE2(n, sec)], 1e-9
    elif case == 'rbe3':
        X, on = np.vstack((X, [10. + 5. * off, 10., off + 0.5])), np.array([n])
        rigid, extra = [RBE3(n, [(1., sec, '111000')])], 1e-5
    m = CrashModel(X0=X, rot=np.ones(len(X), bool), blocks=[ShellQEPH(c, 1., mat, N=3) for c in (c1, c2)],
                   rigid=rigid, contacts=[_Mirror(on, k)] if k else [], T=1e9, dt_nodal='interface')
    m.added_mass = np.where(np.arange(len(X)) < n, 0., extra)
    m.v0 = 1e-6 * np.random.default_rng(1).uniform(-1., 1., X.shape)
    return m


# Largest stable increment over the time step of the rule, by bisection to 0.4 % (700 increments each)
MARGIN = [('none', 1., 0., 1.084), ('tie', 1., 0., 1.998), ('rbe2', 1., 0., 2.066), ('rbe3', 1., 0., 1.090),
          ('none', 1., 100., 0.999), ('tie', 1., 100., 1.156), ('tie', 3., 100., 1.043), ('rbe2', 1., 100., 1.054),
          ('rbe3', 1., 100., 1.393), ('rbe3', 3., 100., 1.330)]


@pytest.mark.parametrize('case,off,stiff,margin', MARGIN)
def test_largest_stable_increment_of_joined_plates(case, off, stiff, margin):
    r"""Margin of the rule on a small deck, decoupled (``none``) and joined

    Runs from random velocities of 1e-6 at a fixed increment of 0.98 and 1.03 times the largest stable
    one of the table (bisection) stay bounded and diverge; the table is the ratio to ``min(dt_node,
    dt_elem)``. The rule has to be at most the largest stable increment with the safety factor 0.9: every
    margin is above 0.9. Without interface stiffness the element time step governs, with a
    margin joined that is not below the decoupled one. Without the moments of the offsets the margin was 0.65 for
    the tie at the offset 3, 0.75 for the RBE2, and 0.65 and 0.24 for the RBE3."""
    assert margin > 0.9
    for f, ok in ((0.98, True), (1.03, False)):
        s = CrashSolver(_joined_plates(case, off, stiff * 210.))
        rule = min(s.nodal_dt.dt_node, s.dt_elem)
        assert (s.nodal_dt.dt_node < 0.5 * s.dt_elem) == (stiff > 0.)          # the interface governs
        dt = f * margin * rule
        s.next_dt = lambda *a, **kw: dt
        s.dt = s.dt_prev = dt
        v = 0.
        try:
            for _ in range(700):
                s.step()
                v = float(s.v.abs().max())
                if not v < 1e-3:                                    # 1000 times the initial velocity
                    break
        except Exception:                                           # singular shell of a diverged run
            v = math.inf
        assert (v < 1e-3) == ok, (f, v)


def test_a_tie_does_not_shorten_the_nodal_time_step():
    r"""The nodal time step with the tie is not below that of the same nodes without it, and a node
    released by a rupture is checked with its own mass and stiffness again"""
    m, tie, *_ = _tied_plates()
    m.rigid = [tie]
    s = CrashSolver(m)
    m0, *_ = _tied_plates()
    m0.rigid = []
    s0 = CrashSolver(m0)
    assert s.nodal_dt.dt_node >= s0.nodal_dt.dt_node * (1. - 1e-12)
    k = s.nodal_dt.stiffness(s, [b.stable_dt() for b in m.blocks])
    i = int(tie.sec[3])
    assert float(s.nodal_dt.kin.move(k, m.rigid)[i]) == 0.
    tie.tied = tie.tied.clone()
    tie.tied[3] = False
    q = s.nodal_dt.kin.move(k, m.rigid)
    assert float(q[i]) == float(k[i]) > 0.
    assert float(q.sum()) == pytest.approx(float(k.sum()), rel=1e-12)


@pytest.mark.parametrize('compiled', [False, True])
def test_free_tied_plates_keep_their_energy(compiled):
    r"""The tied plates move freely for 400 increments at the nodal time step, with torch and compiled
    blocks and tie: the energy stays that of the start. ``ALLIE`` holds the hourglass energy of QEPH, so
    ``ALLHG`` is not added. The error is of second order in the increment (0.24, 0.065 and 0.011 % at
    1, 1/2 and 1/4 of it): below 0.4 %"""
    m, *_ = _tied_plates()
    rng = np.random.default_rng(2)
    X = m.X0
    m.v0 = np.zeros_like(X)
    m.v0[:, 2] = np.cos(np.pi * X[:, 0] / 40.) + 0.5 * np.cos(np.pi * X[:, 1] / 40.) + 0.01 * rng.uniform(-1, 1, len(X))
    if compiled:
        pytest.importorskip('crashproof.explicit.fused_shell').fuse_model(m)
        pytest.importorskip('crashproof.explicit.fused_rigid').fuse_rigid(m)
    s = CrashSolver(m)
    e0 = s.E['ALLKE']
    for _ in range(400):
        s.step()
    assert s.dt == pytest.approx(m.dt_factor * min(s.nodal_dt.dt_node, s.dt_elem), rel=1e-12)
    assert abs(s.E['ALLKE'] + s.E['ALLIE'] - e0) < 4e-3 * e0


def _three_plates(off, k, last=()):
    r"""Three plates of QEPH shells above each other at the distance ``off``, tied in a chain by hand with :func:`~crashproof.explicit.tie_groups.group_ties`;
    stiff springs ``k`` on the nodes of the upper one. ``last``: arguments of the tie of the middle plate to the lower one"""
    from test_tied import grid
    from crashproof.explicit.model import CrashModel
    from crashproof.explicit.plane_stress import ElasticPlaneStress
    from crashproof.explicit.shell4 import ShellQEPH
    from crashproof.explicit.tie_groups import group_ties
    from crashproof.explicit.tied import TiedType2
    mat = ElasticPlaneStress(210., 0.3, 7.85e-6)
    X1, c1 = grid(0., 20., 4, 0., 20., 4, 0., 0)
    X2, c2 = grid(3., 17., 4, 3., 17., 4, off, len(X1))
    X3, c3 = grid(6., 14., 3, 6., 14., 3, 2. * off, len(X1) + len(X2))
    X, a, b = np.vstack((X1, X2, X3)), len(X1), len(X1) + len(X2)
    ties = [TiedType2(np.arange(a, b), c1, dsearch=off + 2., **dict(last)), TiedType2(np.arange(b, len(X)), c2, dsearch=off + 2.)]
    m = CrashModel(X0=X, rot=np.ones(len(X), bool), blocks=[ShellQEPH(c, 1., mat, N=3) for c in (c1, c2, c3)],
                   rigid=group_ties(ties, X)[0], contacts=[_Mirror(np.arange(b, len(X)), k)] if k else [], T=1e9, dt_nodal='interface')
    m.v0 = 1e-6 * np.random.default_rng(1).uniform(-1., 1., X.shape)
    return m


def test_chained_ties_in_the_nodal_time_step():
    r"""Chain of two ties: the stiffness of both upper plates arrives, in full, at nodes with a mass, and the run moves.

    Before, all ties made one transfer, stiffness stayed at the massless nodes of the middle plate, and every increment was zero."""
    m = _three_plates(1., 0.)
    s = CrashSolver(m)
    assert s.nodal_dt.kin.chain and s.nodal_dt.dt_node > 0.3 * s.dt_elem
    k = s.nodal_dt.stiffness(s, [b.stable_dt() for b in m.blocks])
    q = s.nodal_dt.kin.move(k, m.rigid)
    assert float(q[25:].abs().max()) == 0. and float(q.sum()) == pytest.approx(float(k.sum()), rel=1e-12)
    for _ in range(5):
        s.step()
    assert s.inc == 5 and s.t > 0.


# Largest stable increment over the time step of the rule, by bisection to 3 % (400 increments each)
CHAIN = [('near', 1., {}, 1.17), ('far', 3., {}, 1.086), ('free', 3., {'free_rotation': True}, 1.58),
         ('pin', 3., {'free_rotation': True, 'face': 0.5}, 2.49), ('flag4', 3., {'spotflag': 4}, 1.61)]


@pytest.mark.parametrize('case,off,last,margin', CHAIN, ids=[c[0] for c in CHAIN])
def test_increment_of_chained_ties_is_stable(case, off, last, margin):
    r"""With stiff springs at the nodes of the upper plate of a chain, runs from random velocities at 0.95 times the largest stable
    increment of the table stay bounded and diverge at 1.1 times; every margin is above the safety factor 0.9"""
    assert margin > 0.9
    for f, ok in ((0.95, True), (1.1, False)):
        s = CrashSolver(_three_plates(off, 100. * 210., last.items()))
        assert 0. < s.nodal_dt.dt_node < 0.5 * s.dt_elem             # the springs govern
        dt = f * margin * s.nodal_dt.dt_node
        s.next_dt = lambda *a, **kw: dt
        s.dt = s.dt_prev = dt
        v = 0.
        try:
            for _ in range(400):
                s.step()
                v = float(s.v.abs().max())
                if not v < 1e-3:                                    # 1000 times the initial velocity
                    break
        except Exception:                                           # singular shell of a diverged run
            v = math.inf
        assert (v < 1e-3) == ok, (f, v)


def test_a_zero_increment_is_an_error():
    r"""An increment of zero stops the run with a message that names the node; before, ``step`` returned without a step for ever"""
    m = _three_plates(1., 0.)
    s = CrashSolver(m)
    s.mass[0] = 0.
    with pytest.raises(RuntimeError, match=r'time increment is 0 .*node 0 '):
        s.step()
