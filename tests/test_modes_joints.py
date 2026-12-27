r"""Natural frequencies of models with joints (:mod:`crashproof.explicit.modes`): springs, fasteners, rupture ties, cohesive contacts, RBE3 and
locked pretension sections, against closed forms and against the eigenvalues of matrices assembled one degree of freedom at a time."""
import math
import os
import sys

import numpy as np
import pytest
import torch
from scipy.linalg import eigh

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_joint_sum import BIG, QUADS, _layers, _stack  # noqa: E402

from crashproof.explicit.beam import Beam  # noqa: E402
from crashproof.explicit.cohesive import BilinearTractionSeparation  # noqa: E402
from crashproof.explicit.cohesive_contact import CohesiveContact  # noqa: E402
from crashproof.explicit.fastener import FastenerLaw, Fasteners  # noqa: E402
from crashproof.explicit.fused_shell import fuse_model  # noqa: E402
from crashproof.explicit.model import CrashModel, Prescribed  # noqa: E402
from crashproof.explicit.modes import TangentProduct, lowest_modes  # noqa: E402
from crashproof.explicit.plane_stress import ElasticPlaneStress  # noqa: E402
from crashproof.explicit.pretension import ElementCut, PretensionSection, add_pretension  # noqa: E402
from crashproof.explicit.rbe import RBE3  # noqa: E402
from crashproof.explicit.rigid import RigidBody  # noqa: E402
from crashproof.explicit.shell4 import Shell4, ShellQEPH  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402
from crashproof.explicit.spring import Spring4, SpringLaw  # noqa: E402
from crashproof.explicit.tied_rupture import TiedType2Rupture  # noqa: E402

torch.set_default_dtype(torch.float64)
TWO_PI = 2. * math.pi


def assembled(s, n):
    r"""``n`` lowest frequencies from the matrix assembled with one difference per degree of freedom (no colouring, no node pattern)"""
    nn = s.nn
    K = np.zeros((6 * nn, 6 * nn))
    with TangentProduct(s) as P:
        for j in range(6 * nn):
            x = torch.zeros(6 * nn)
            x[j] = 1.
            K[:, j] = P.product(x.reshape(nn, 6)).cpu().numpy().reshape(-1)
    M = np.repeat(np.stack([s.mass.cpu().numpy(), s.Ir.cpu().numpy()], 1), 3, axis=1).reshape(-1)
    on = ~s.presc.cpu().numpy().reshape(-1) & (M > 0)
    lam = eigh(0.5 * (K + K.T)[np.ix_(on, on)], np.diag(M[on]), eigvals_only=True)
    lam = lam[lam > 1e-9 * lam.max()]
    return np.sqrt(lam[:n]) / TWO_PI


@pytest.mark.parametrize('kinds', [('spring',), ('tie',), ('cohesive',), ('fasteners',), ('cohesive', 'fasteners'), ('tie', 'spring', 'fasteners')])
@pytest.mark.parametrize('compiled', [False, True])
def test_against_the_assembled_matrix(kinds, compiled):
    r"""Elastic shells joined by each kind of joint and by several, one edge held: the first six frequencies are those of the matrix
    assembled one degree of freedom at a time (1e-5)"""
    def make():
        m = _stack(kinds, K=100.)
        m.v0 = None
        m.prescribed = [Prescribed(np.nonzero(m.X0[:, 0] == 0)[0], range(6))]
        if compiled:
            fuse_model(m)
        return CrashSolver(m)
    s = make()
    r = lowest_modes(s, 6)
    assert np.allclose(r.frequency, assembled(make(), 6), rtol=1e-5)
    assert r.product_error < 1e-5 and r.n_negative == 0


@pytest.mark.parametrize('offset', ['main', 'rotations', 'filtered', 'normals'])
def test_cohesive_offsets(offset):
    r"""The options of the shell offsets act on other nodes (rotations, neighbouring segments): the matrix contains them"""
    X = _layers(2, 0.5)
    X[9:, :2] = 5. + 0.8 * (X[9:, :2] - 5.)
    b = CohesiveContact(QUADS + 9, QUADS, BilinearTractionSeparation(100., 1e9, 1e9, 1e18, 1e18), t_main=0.5, t_sec=0.5, dsearch=2.,
                        offset=offset, layer_contact=False)
    S = [Shell4(QUADS + 9 * k, 0.5, ElasticPlaneStress(70000., 0.3, 1.6e-9)) for k in range(2)]
    make = lambda: CrashSolver(CrashModel(X0=X, rot=np.ones(18, bool), blocks=S + [b], T=1.,
                                          prescribed=[Prescribed(np.nonzero(X[:9, 0] == 0)[0], range(6))]))
    s = make()
    r = lowest_modes(s, 5)
    assert r.product_error < 1e-5 and np.allclose(r.frequency, assembled(s, 5), rtol=1e-5)


@pytest.mark.parametrize('kind, k', [('spring', (9 * 700., None)), ('tie', (9 * 700., 9 * 700.)), ('cohesive', (50. * 400., 20. * 400.)),
                                     ('fasteners', (800., 500.))])
def test_two_masses_and_a_joint(kind, k):
    r"""Two rigid plates joined by one joint, free along its normal or along the shear direction only:
    `f = \sqrt{k(1/m_1 + 1/m_2)}/2\pi` with the normal and the shear stiffness of the joint (1e-6)"""
    m1, m2, gap = 2e-3, 5e-3, 2.
    X = np.concatenate((_layers(2, gap), [[10., 10., 0.], [10., 10., gap]]))
    lo, up = QUADS, QUADS + 9
    for d, kd in zip((2, 0), k):
        if kd is None:                                       # a Spring4 has no shear stiffness
            continue
        b = {'spring': lambda: Spring4(np.stack((np.arange(9), np.arange(9) + 9), 1), 0., SpringLaw(K=700.)),
             'tie': lambda: TiedType2Rupture(np.arange(9) + 9, lo, BIG, BIG, 700., area=1., dsearch=5.),
             'cohesive': lambda: CohesiveContact(up, lo, BilinearTractionSeparation(50., 1e6, 1e6, 1e15, 1e15, ES=20.), t_main=gap, t_sec=gap,
                                                 dsearch=5., offset='main', layer_contact=False),
             'fasteners': lambda: Fasteners(np.array([[10., 10., 1.]]), [lo, up], FastenerLaw(800., 500., evolution='none'), radius=30.)}[kind]()
        mass = np.zeros(20)
        mass[:9], mass[9:18] = m1 / 10, m2 / 10
        mass[18], mass[19] = m1 / 10, m2 / 10
        mod = CrashModel(X0=X, blocks=[b], added_mass=mass, rot=np.r_[np.zeros(18, bool), True, True],
                         rigid=[RigidBody(18, np.arange(9)), RigidBody(19, np.arange(9) + 9)], T=1.,
                         prescribed=[Prescribed([18, 19], [q for q in range(6) if q != d])])
        r = lowest_modes(CrashSolver(mod), 1)
        assert r.frequency[0] == pytest.approx(math.sqrt(kd * (1 / m1 + 1 / m2)) / TWO_PI, rel=1e-6)
        assert r.n_zero == 1


def test_rbe3_with_an_arm():
    r"""Four masses that move along z only, an RBE3 whose reference node lies outside their centre, and a spring from it to a fixed point:
    `\omega^2 = K(1/m + e^2/I)` from the mean and the tilt of the masses (1e-6: the masses have three motions
    without stiffness, and the shift that allows for them costs digits)"""
    a, e, m, K = 10., 7., 4e-3, 300.
    X = np.array([[0, 0, 0], [a, 0, 0], [a, a, 0], [0, a, 0], [a / 2 + e, a / 2, 0], [a / 2 + e, a / 2, -5.]], float)
    I = m * a * a / 4
    mod = CrashModel(X0=X, blocks=[Spring4([[5, 4]], 0., SpringLaw(K=K))], added_mass=np.r_[np.full(4, m / 4), 0., 1e-3], T=1.,
                     rot=np.zeros(6, bool), rigid=[RBE3(4, [(1., [0, 1, 2, 3])])],
                     prescribed=[Prescribed(np.arange(4), (0, 1)), Prescribed([5], (0, 1, 2))])
    r = lowest_modes(CrashSolver(mod), 1)
    assert r.frequency[0] == pytest.approx(math.sqrt(K * (1 / m + e * e / I)) / TWO_PI, rel=1e-6)


def test_pretension_section():
    r"""A bolt of beams with a closed pretension section has the frequencies of the bolt without a cut (1e-6); while the section is
    tightened its length is free, and the function says what to do"""
    ne, L = 6, 30.
    X = np.stack([np.zeros(ne + 1), np.zeros(ne + 1), np.linspace(0., L, ne + 1)], 1)

    def make(**kw):
        b = Beam(np.stack([np.arange(ne), np.arange(1, ne + 1)], 1), 20., 32., 32., 64., 200e3, 0.3, 7.85e-9)
        m = CrashModel(X0=X, rot=np.ones(ne + 1, bool), blocks=[b], prescribed=[Prescribed([0, ne], range(6))], T=1.)
        if kw:
            add_pretension(m, PretensionSection(ElementCut(b, 2), **kw))
        return CrashSolver(m)
    a, b = lowest_modes(make(), 4), lowest_modes(make(mode='locked', delta0=0.), 4)
    assert np.allclose(a.frequency, b.frequency, rtol=1e-6)
    with pytest.raises(NotImplementedError, match='after t_lock'):
        lowest_modes(make(force=100., t_lock=1e-3), 1)


@pytest.mark.parametrize('compiled', [False, True])
def test_the_run_is_the_same_afterwards(compiled):
    r"""Computing the frequencies in the middle of a run with all joints leaves the state bit for bit"""
    def make():
        m = _stack(('cohesive', 'fasteners', 'tie', 'spring'), K=100.)
        m.v0 = 1e3 * m.v0
        if compiled:
            fuse_model(m)
        return CrashSolver(m)
    a, b = make(), make()
    for _ in range(2):
        for _ in range(15):
            a.step(), b.step()
        lowest_modes(b, 2)
        for x, y in [(a, b)] + list(zip(a.model.blocks, b.model.blocks)):
            for k, v in vars(x).items():
                if isinstance(v, torch.Tensor):
                    assert torch.equal(torch.nan_to_num(v), torch.nan_to_num(getattr(y, k))), (type(x).__name__, k)
    assert a.E == b.E


def test_fastened_strips():
    r"""Two clamped strips on each other, joined by a row of stiff fasteners along their length, bend together: between the frequency of
    two loose strips (that of one strip) and of a strip of twice the thickness, and above the loose value by more than half of the way"""
    L, w, t, n, E, rho = 100., 10., 1., 20, 70e3, 2.7e-9
    x, y = np.meshgrid(np.linspace(0, L, n + 1), np.linspace(0, w, 3), indexing='ij')
    P = np.stack([x.ravel(), y.ravel(), 0 * x.ravel()], 1)
    i = np.arange(3 * (n + 1)).reshape(n + 1, 3)
    c = np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)
    N = len(P)
    X = np.concatenate((P, P + [0, 0, t]))
    pts = np.stack([np.linspace(5., 95., 10), np.full(10, w / 2), np.full(10, t / 2)], 1)

    def f(K):
        b = [ShellQEPH(c + k * N, t, ElasticPlaneStress(E, 0., rho)) for k in range(2)]
        if K:
            b.append(Fasteners(pts, [c, c + N], FastenerLaw(K, K, evolution='none'), radius=6.))
        return lowest_modes(CrashSolver(CrashModel(X0=X, rot=np.ones(2 * N, bool), blocks=b, T=1.,
                                                   prescribed=[Prescribed(np.nonzero(X[:, 0] == 0)[0], range(6))])), 1).frequency[0]
    one = 1.8751040687 ** 2 / (TWO_PI * L ** 2) * math.sqrt(E * t ** 2 / 12 / rho)
    loose, stiff = f(0.), f(1e5)
    assert loose == pytest.approx(one, rel=5e-3)
    assert 1.5 * one < stiff < 2. * one * 1.005
