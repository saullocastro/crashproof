r"""Time step of models with several blocks of joints without mass (:mod:`crashproof.explicit.joint_sum`).

The increment is compared with the critical one `2 / \omega_{max}` of the assembled masses and joints, from a stiffness matrix by central
differences of the forces; the runs check that it is stable, in all ways to run a model."""
import math
import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from crashproof.explicit import distributed as D  # noqa: E402
from crashproof.explicit.batch_models import BatchSolver  # noqa: E402
from crashproof.explicit.cohesive import BilinearTractionSeparation  # noqa: E402
from crashproof.explicit.cohesive_contact import CohesiveContact  # noqa: E402
from crashproof.explicit.fastener import FastenerLaw, Fasteners  # noqa: E402
from crashproof.explicit.fused_shell import fuse_model  # noqa: E402
from crashproof.explicit.joint_sum import joint_groups  # noqa: E402
from crashproof.explicit.model import CrashModel  # noqa: E402
from crashproof.explicit.plane_stress import ElasticPlaneStress  # noqa: E402
from crashproof.explicit.shell4 import Shell4  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402
from crashproof.explicit.spring import Spring4, SpringLaw  # noqa: E402
from crashproof.explicit.tied_rupture import TiedType2Rupture  # noqa: E402

F64 = dict(dtype=torch.float64)
QUADS = np.array([[0, 1, 4, 3], [1, 2, 5, 4], [3, 4, 7, 6], [4, 5, 8, 7]])
BIG = ([0., 1.], [1e9, 1e9])                                   # a limit that is never reached


def _layers(n, gap=2., size=10.):
    r"""``n`` plates of 2 x 2 squares above each other"""
    return np.array([[size * i, size * j, gap * k] for k in range(n) for j in range(3) for i in range(3)])


def _joint(kind, k, n=1, gap=2.):
    r"""A joint of about the same nodal frequency for each kind, between the layers ``k`` and ``k + 1`` (fasteners: ``n`` more layers)"""
    lo, up = QUADS + 9 * k, QUADS + 9 * (k + 1)
    if kind == 'fasteners':
        z = gap * (k + 0.5)
        return Fasteners(np.array([[4., 4., z]]), [QUADS + 9 * (k + j) for j in range(n + 1)], FastenerLaw(800., 500., evolution='none'), radius=12.)
    if kind == 'cohesive':
        return CohesiveContact(up, lo, BilinearTractionSeparation(50., 100., 100., 1e6, 1e6), t_main=gap, t_sec=gap, dsearch=2.5 * gap,
                               offset='main', layer_contact=False)
    if kind == 'tie':
        return TiedType2Rupture(np.arange(9) + 9 * (k + 1), lo, BIG, BIG, 700., area=1., dsearch=2.5 * gap)
    return Spring4(np.stack((np.arange(9) + 9 * k, np.arange(9) + 9 * (k + 1)), 1), 0., SpringLaw(K=700.))


def _model(joints, n=2, shift=0., factor=0.9, T=1.):
    r"""Point masses at the nodes of ``n`` plates; ``shift``: the upper plates are moved, so that nodes meet the interior of segments"""
    X = _layers(n)
    X[9:, :2] = 5. + (1. - shift) * (X[9:, :2] - 5.)
    m = 1e-3 * (1. + 0.5 * np.arange(9 * n) / (9 * n))
    return CrashModel(X0=X, blocks=joints, added_mass=m, T=T, dt_factor=factor)


def _omega(s):
    r"""Largest circular frequency of the masses and blocks of the solver ``s``, from central differences of the forces"""
    n, h = 3 * s.nn, 1e-6
    u0, K = s.u.clone(), torch.zeros(3 * s.nn, 3 * s.nn, **F64)

    def force(u):
        s.u = u
        s.fint.zero_()
        for b in s.model.blocks:
            b.forces(s, 1e-300)
        return s.fint.reshape(-1).clone()
    for k in range(n):
        e = torch.zeros(n, **F64)
        e[k] = h
        K[:, k] = (force(u0 + e.reshape(-1, 3)) - force(u0 - e.reshape(-1, 3))) / (2. * h)
    s.u = u0
    w = s.mass.repeat_interleave(3) ** -0.5
    return math.sqrt(float(torch.linalg.eigvalsh(w[:, None] * 0.5 * (K + K.T) * w[None]).max()))


def ratio(make, compiled=False, **kw):
    r"""Increment before the safety factor over the critical one; ``make()`` gives the joints"""
    m = _model(make(), **kw)
    if compiled:
        fuse_model(m)
    s = CrashSolver(m)
    s.next_dt()
    return s.dt_elem * _omega(CrashSolver(_model(make(), **kw))) / 2.


KINDS = ('fasteners', 'cohesive', 'tie', 'spring')
PAIRS = [(a, b) for i, a in enumerate(KINDS) for b in KINDS[i:]]


@pytest.mark.parametrize('compiled', [False, True])
@pytest.mark.parametrize('a, b', PAIRS)
def test_two_blocks_at_common_nodes(a, b, compiled):
    r"""Two blocks between the same two plates, in both orders: the step is not above the critical one, and not below 0.4 of it (the sums
    of absolute values are not sharp). The order does not change it."""
    r = [ratio(lambda: [_joint(q, 0) for q in o], compiled, shift=s) for o in ((a, b), (b, a)) for s in (0., 0.3)]
    assert 0.4 < min(r) and max(r) <= 1. + 1e-6                # 1e-6: the difference quotient
    assert r[:2] == pytest.approx(r[2:], rel=1e-9)


@pytest.mark.parametrize('kind', KINDS)
@pytest.mark.parametrize('n', [3, 4, 5])
def test_stack(kind, n):
    r"""One block per interface of ``n`` layers: at most the critical step, and at least 0.4 of it for any number of layers. A step passed
    from one interface to the next would give less with each layer."""
    r = [ratio(lambda: [_joint(kind, k) for k in range(n - 1)], n=n, shift=s) for s in (0., 0.3)]
    assert 0.4 < min(r) and max(r) <= 1. + 1e-6


def test_stack_of_springs_and_cohesive_contacts_in_the_limit():
    r"""Coincident nodes with equal masses in one line, joined alternately by ties and springs: the critical step is that of a chain,
    `\omega^2 = (4 k / m) \sin^2(\pi (N - 1) / (2 N))`, and the bound is `4 k / m`"""
    for n in (3, 5):
        X = _layers(n)
        J = [_joint('tie' if k % 2 else 'spring', k) for k in range(n - 1)]
        s = CrashSolver(CrashModel(X0=X, blocks=J, added_mass=np.full(9 * n, 1e-3), T=1., dt_factor=0.9))
        s.next_dt()
        assert s.dt_elem == pytest.approx(2. / math.sqrt(4. * 700. / 1e-3), rel=1e-12)
        assert _omega(s) ** 2 == pytest.approx(4. * 700. / 1e-3 * math.sin(math.pi * (n - 1) / (2 * n)) ** 2, rel=1e-6)


def test_mix_of_all_kinds():
    r"""Five layers with all kinds of joints, one fastener through three layers and overlapping fasteners"""
    make = lambda: [_joint('fasteners', 0, 2), _joint('cohesive', 0), _joint('tie', 1), _joint('spring', 1), _joint('cohesive', 2),
                    _joint('spring', 3), _joint('fasteners', 2), _joint('fasteners', 2), _joint('tie', 3)]
    for s in (0., 0.3):
        assert 0.3 < ratio(make, n=5, shift=s) <= 1. + 1e-6


@pytest.mark.parametrize('compiled', [False, True])
def test_one_block(compiled):
    r"""One block whose joints share nodes: ties with the same main nodes (1.45 times the critical step on their own) and overlapping
    fasteners (1.35 and 1.91)"""
    pts = np.array([[4., 4., 1.], [5., 5., 1.], [4., 5., 1.], [5., 4., 1.]])
    fast = lambda n: [Fasteners(pts[:n], [QUADS, QUADS + 9], FastenerLaw(800., 500., evolution='none'), radius=12.)]
    r = [ratio(lambda: [_joint('tie', 0)], compiled, shift=s) for s in (0., 0.3, 0.7)] + [ratio(lambda: fast(n), compiled) for n in (2, 3, 4)]
    assert 0.4 < min(r) and max(r) <= 1. + 1e-6


def test_groups():
    r"""All springs without mass are one block for the sum; one block of springs, of cohesive contact or of fasteners without common nodes
    keeps its own step"""
    for kind, alone in (('cohesive', False), ('fasteners', False), ('tie', True)):
        s = CrashSolver(_model([_joint(kind, 0)]))
        s.next_dt()
        assert (s._joint_sum is not None) == alone
    S = [_joint('spring', 0), _joint('spring', 1)]
    m = _model(S, n=3)
    s = CrashSolver(m)
    s.next_dt()
    assert joint_groups(m.blocks) == [S] and s._joint_sum is None
    F = _joint('fasteners', 0)
    s = CrashSolver(_model(S + [F], n=3))
    s.next_dt()
    assert joint_groups(s.model.blocks) == [[F], S] and s._joint_sum is not None


# ------------------------------------------------------------------------------------------------
def _stack(kinds, K=1e6, factor=0.9, T=1.):
    r"""Elastic shells of thickness 0.25 above each other, one block of joints per interface; the second layer gets a disturbance. The
    stiff interface sets the increment"""
    n = len(kinds) + 1
    X, Q = _layers(n, 0.25), []
    for k, kind in enumerate(kinds):
        lo, up = QUADS + 9 * k, QUADS + 9 * (k + 1)
        if kind == 'cohesive':
            Q.append(CohesiveContact(up, lo, BilinearTractionSeparation(K, 1e9, 1e9, 1e16, 1e16), t_main=0.25, t_sec=0.25, layer_contact=False))
        elif kind == 'tie':
            Q.append(TiedType2Rupture(np.arange(9) + 9 * (k + 1), lo, BIG, BIG, 25. * K, area=1., dsearch=1.))
        elif kind == 'spring':
            Q.append(Spring4(np.stack((np.arange(9) + 9 * k, np.arange(9) + 9 * (k + 1)), 1), 0., SpringLaw(K=25. * K)))
        else:
            Q.append(Fasteners(np.array([[4., 4., 0.25 * k + 0.1]]), [lo, up], FastenerLaw(100. * K, 100. * K, evolution='none'), radius=12.))
    v = np.zeros((9 * n, 3))
    v[9:18, 2] = np.random.default_rng(0).standard_normal(9)
    S = [Shell4(QUADS + 9 * k, 0.25, ElasticPlaneStress(70000., 0.3, 1.6e-9)) for k in range(n)]
    return CrashModel(X0=X, rot=np.ones(9 * n, bool), blocks=S + Q, v0=v, T=T, dt_factor=factor)


def _growth(s, n=1500):
    r"""Largest kinetic energy over the first one"""
    e0, top = float(s.E['ALLKE']), 0.
    for _ in range(n):
        s.step()
        top = max(top, float(s.E['ALLKE']) / e0)
        if not top < 1e3:
            break
    return top


@pytest.mark.parametrize('way', ['torch', 'compiled', 'device'])
@pytest.mark.parametrize('kinds', [('tie',), ('cohesive',) * 2, ('fasteners',) * 2, ('tie',) * 2, ('tie', 'fasteners'), ('cohesive', 'tie', 'spring')],
                         ids='-'.join)
def test_layers_are_stable(kinds, way):
    r"""Shell layers with one block of joints per interface at 0.9 of the step: the kinetic energy never exceeds twice the first one
    (undamped, so it cannot exceed the first one by more than the error of an energy at mid-increment). Before, two cohesive contacts were unstable
    after some ten increments."""
    m = _stack(kinds)
    if way != 'torch':
        fuse_model(m)
    assert _growth(CrashSolver(m, device_time=way == 'device'), 300 if way == 'torch' else 1500) < 2.


def _steps(s, n=25):
    r"""The increments and the displacements of ``n`` increments"""
    H = []
    for _ in range(n):
        s.step()
        H.append(float(s.dt_prev))
    return H, s.u.cpu().clone()


ALL = ('cohesive', 'tie', 'spring', 'fasteners')


def _compiled(m):
    fuse_model(m)
    return m


@pytest.mark.parametrize('way', ['compiled', 'device', 'cuda', 'cuda device', 'cuda graph'])
def test_ways_to_run_agree(way):
    r"""Five layers with one joint of each kind: the increments of the torch blocks to round-off, and the displacements
    (the forces of the compiled fasteners agree to 1e-9, also alone)"""
    dev = 'cuda' if way.startswith('cuda') else 'cpu'
    if dev == 'cuda' and not torch.cuda.is_available():
        pytest.skip('no CUDA')
    a, u = _steps(CrashSolver(_stack(ALL, 1e4)))
    kw = dict(device_time=way in ('device', 'cuda device', 'cuda graph'))
    if way == 'cuda graph':
        kw['cuda_graph'] = True
    b, x = _steps(CrashSolver(_compiled(_stack(ALL, 1e4)), device=dev, **kw))
    assert b == pytest.approx(a, rel=1e-10) and float((x - u).abs().max()) < 1e-7 * float(u.abs().max())


@pytest.mark.parametrize('device', [False, True])
def test_batch(device):
    r"""Designs of a batch with several blocks of joints, with one and with one of each kind have the time steps of their single runs, bit for
    bit: the sum is that of each design, not of the batch. In the device-time mode each design has its own increment: 20 increments are equal"""
    make = [lambda: _compiled(_stack(('cohesive', 'cohesive'), 1e4)), lambda: _compiled(_stack(('spring',), 1e4)), lambda: _compiled(_stack(ALL, 1e4))]
    one, B = [CrashSolver(f(), device_time=device) for f in make], BatchSolver([f() for f in make], device_time=device)
    if device:
        for _ in range(20):
            for s in one + [B]:
                s.step()
        assert all(torch.equal(v.u, s.u) for v, s in zip(B.views, one))
    for s in one + [B]:
        s.current_dt()
    assert [v._joint_sum is not None for v in B.views] == [True, False, True]
    for v, s in zip(B.views, one):
        assert all(torch.equal(v._dt_last[i], s._dt_last[i]) for i in s._dt_last)


def _part_of_run(rank, path):
    s = D.DistributedSolver(_stack(ALL, 1e4))
    H, _ = _steps(s)
    torch.save(H, '%s/%d.pt' % (path, rank))


def test_decomposed(tmp_path):
    r"""Two processes take the increments of one"""
    D.spawn(_part_of_run, 2, (str(tmp_path),), threads=1)
    a = _steps(CrashSolver(_stack(ALL, 1e4)))[0]
    for k in (0, 1):
        assert torch.load(str(tmp_path / ('%d.pt' % k)), weights_only=True) == pytest.approx(a, rel=1e-10)
