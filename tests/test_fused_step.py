r"""Compiled nodal loops of the increment (fused_step.py) against the torch loops of CrashSolver.step"""
import json

import numpy as np
import pytest
import torch

from crashproof.explicit.fused_shell import fuse_model
from crashproof.explicit.fused_step import LAZY, why_not
from crashproof.explicit.model import Amplitude, CrashModel, Load, Prescribed
from crashproof.explicit.plane_stress import J2JohnsonCookPlaneStress, JohnsonCookHardening
from crashproof.explicit.restart import load_restart, save_restart
from crashproof.explicit.shell4 import Shell4
from crashproof.explicit.solver import CrashSolver

STATE = ('u', 'th', 'v', 'w', 'a', 'wdot', 'rf', 'rm', 'fint', 'mint', 'fext', 'mext')


def model(n=8, fused=True):
    x, y = np.meshgrid(np.arange(n + 1.), np.arange(n + 1.), indexing='ij')
    X = np.stack((x, y, 0. * x), 2).reshape(-1, 3) * 5.
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing='ij')
    k = (i * (n + 1) + j).ravel()
    b = Shell4(np.stack((k, k + n + 1, k + n + 2, k + 1), 1), 1.6, J2JohnsonCookPlaneStress(73., .33, 2.78e-6, JohnsonCookHardening(.42, .68, .73)), N=5)
    left, right, mid = (np.flatnonzero(np.abs(X[:, 0] - q) < 1e-9) for q in (0., 5. * n, 5. * (n // 2)))
    ramp = Amplitude('table', [0., .02, 1.], [0., 1., 1.])
    m = CrashModel(X, np.ones(len(X), bool), [b], T=1., v0=np.stack((0. * X[:, 0], 0. * X[:, 0], 5. * np.sin(X[:, 0] / 9.)), 1),
                   prescribed=[Prescribed(left, range(6)), Prescribed(right, [0, 1], 'velocity', np.array([20., 1.]), ramp),
                               Prescribed(right[:3], [2, 4], 'displacement', 0.5, ramp)],
                   loads=[Load(mid, 2, 0.02, ramp), Load(mid, 3, 0.01, ramp)])
    if fused:
        fuse_model(m, strict=True)
    return m


def pair(n=8):
    s, t = CrashSolver(model(n)), CrashSolver(model(n))
    t.compiled_step = False
    return s, t


def same(s, t):
    for k in STATE:
        assert torch.equal(getattr(s, k), getattr(t, k)), k
    assert (s.t, s.dt, s.dt_prev) == (t.t, t.dt, t.dt_prev)
    size = sum(abs(t.E[k]) for k in ('ALLKE', 'ALLIE', 'ALLWK'))
    for k, v in t.E.items():
        assert abs(s.E[k] - v) <= (0. if k in LAZY else 1e-13 * size), k


def test_motion_is_that_of_torch_bit_for_bit():
    s, t = pair()
    for _ in range(120):
        s.step()
        t.step()
    assert s.compiled_step is True and t.E['ALLPD'] > 0.
    same(s, t)


def test_large_model_and_threads():
    r"""More nodes than NPAR: threads; the sums do not depend on their number"""
    E, old = [], torch.get_num_threads()
    try:
        for k in (1, 3, 4):
            torch.set_num_threads(k)
            s = CrashSolver(model(70))
            for _ in range(8):
                s.step()
            E.append((s.E['ALLKE'], s.E['ALLWK'], s.u.clone()))
        t = CrashSolver(model(70))
        t.compiled_step = False
        for _ in range(8):
            t.step()
    finally:
        torch.set_num_threads(old)
    assert E[0][:2] == E[1][:2] == E[2][:2] and all(torch.equal(e[2], t.u) for e in E)
    same(s, t)


@pytest.mark.parametrize('change', ('none', 'load', 'rotation', 'angular'))
def test_model_of_solids_leaves_the_rotations_out(change):
    r"""Without nodes that rotate the loops of the rotations are left out; a load, a prescribed rotation or an angular velocity brings them back"""
    from crashproof.explicit.hex8r import ElasticSolid, Hex8R
    from crashproof.explicit.model import CrashModel, Load, Prescribed
    g = np.stack(np.meshgrid(*[np.arange(4.)] * 3, indexing='ij'), 3).reshape(-1, 3)
    k = lambda i, j, l: (i * 4 + j) * 4 + l
    conn = np.array([[k(i, j, l), k(i + 1, j, l), k(i + 1, j + 1, l), k(i, j + 1, l), k(i, j, l + 1), k(i + 1, j, l + 1), k(i + 1, j + 1, l + 1), k(i, j + 1, l + 1)]
                     for i in range(3) for j in range(3) for l in range(3)])
    out = []
    for compiled in (True, False):
        m = CrashModel(X0=g, blocks=[Hex8R(conn, ElasticSolid(73., .33, 2.78e-6))], v0=.3 * np.random.default_rng(0).standard_normal(g.shape), T=1.)
        m.prescribed.append(Prescribed(np.arange(16), (0, 1, 2) + ((3,) if change == 'rotation' else ()), 'velocity', .1))
        if change == 'load':
            m.loads.append(Load(np.arange(48, 64), 2, .01))
        fuse_model(m)
        s = CrashSolver(m)
        s.compiled_step = compiled
        for i in range(30):
            s.step()
            if i == 10 and change == 'angular':
                s.w = s.w + 1.
        if compiled:
            assert s._ck.flat == (change in ('none', 'angular'))
            if change == 'none':                                               # the zeros stay the same array, so that nothing is looked at again
                z = s._ck.zero
                s.step()
                assert s._ck.zero is z and s.w is z
        else:
            s.step() if change == 'none' else None
        out.append((s.u, s.v, s.a, s.th, s.w, s.wdot, s.rf, s.rm, s.mext, s.t, s.E['ALLKE'], s.E['ALLWK'], s.E['ALLIE']))
    for x, y in zip(*out):
        assert torch.equal(x, y) if torch.is_tensor(x) else abs(x - y) <= 1e-12 * abs(y)


def test_arrays_that_the_caller_keeps_do_not_change():
    s, _ = pair()
    s.step()
    kept = [(k, getattr(s, k), getattr(s, k).clone()) for k in ('u', 'v', 'a', 'rf', 'fext')]
    view, numpy = s.u[3:5], s.th.numpy()
    v0, n0 = view.clone(), numpy.copy()
    for _ in range(6):
        s.step()
    assert all(torch.equal(x, y) for _, x, y in kept) and torch.equal(view, v0) and np.array_equal(numpy, n0)


def test_lazy_energies_read_as_a_dict():
    s, t = pair()
    E = s.E if s._compiled_loops() else None
    for _ in range(30):
        s.step()
        t.step()
    assert E is s.E and E['ALLIE'] == t.E['ALLIE'] != 0.
    r = CrashSolver(model())
    for _ in range(30):
        r.step()
    s.E._stale.update(LAZY)
    assert r.E == s.E and not r.E._stale and not s.E._stale
    s.step(), t.step()
    want = {k: pytest.approx(v, rel=1e-12, abs=1e-15) for k, v in t.E.items()}
    for read in (dict, lambda q: {**q}, lambda q: q.copy(), lambda q: json.loads(json.dumps(q)), lambda q: {k: q.get(k) for k in q}):
        s.E._stale.update(LAZY)
        for k in LAZY:
            dict.__setitem__(s.E, k, -1.)
        assert read(s.E) == want
    s.E['ALLIE'] = 3.
    assert s.E['ALLIE'] == 3.


def test_changed_supports_are_seen():
    s, t = pair()
    for q in (s, t):
        for _ in range(5):
            q.step()
        q.presc[40, 2] = True
        for _ in range(5):
            q.step()
    same(s, t)


def test_restart(tmp_path):
    s, t = pair()
    for _ in range(20):
        s.step()
    save_restart(s, tmp_path / 'a.pt')
    q = CrashSolver(model())
    load_restart(q, tmp_path / 'a.pt')
    assert q.E == s.E
    for _ in range(20):
        s.step(), q.step()
    same(s, q)


def test_reasons_for_torch():
    s = CrashSolver(model(fused=False))
    assert 'no compiled part' in why_not(s)
    s.step()
    assert s.compiled_step is False
    assert why_not(CrashSolver(model())) is None
