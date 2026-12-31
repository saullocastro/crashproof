r"""The repairs for more threads change no bit: tied pairs left out inside the search, prescribed dofs and small ties on several threads, equal shares of shells"""
import importlib.util
import math
import os
import sys

import numpy as np
import pytest
import torch

FOLDER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'verif', 'crash', 'cpu_threads')


@pytest.fixture(scope='module')
def models():
    old = list(sys.path), sys.modules.pop('decks', None)
    try:
        spec = importlib.util.spec_from_file_location('cpu_threads_models', os.path.join(FOLDER, 'models.py'))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        yield m
    finally:
        sys.path[:] = old[0]
        sys.modules.pop('decks', None)
        if old[1] is not None:
            sys.modules['decks'] = old[1]


@pytest.fixture
def threads():
    n = torch.get_num_threads()
    yield torch.set_num_threads
    torch.set_num_threads(n)


def _solver(path):
    from crashproof.explicit.from_abaqus import model_from_abaqus
    from crashproof.explicit.fused_contact import fuse_contacts
    from crashproof.explicit.fused_shell import fuse_model
    from crashproof.explicit.fused_tied import fuse_ties
    from crashproof.explicit.solver import CrashSolver
    m = model_from_abaqus(path)
    fuse_model(m)
    fuse_ties(m)
    fuse_contacts(m)
    for c in m.contacts:
        c.rebuild_every, c.margin_user = 0, 2.
    return CrashSolver(m)


@pytest.fixture(scope='module')
def deck(models, tmp_path_factory):
    r"""Four tubes with a section and two ties of 231 nodes each: 7,360 shells"""
    p = str(tmp_path_factory.mktemp('crush') / 'crush.inp')
    with open(p, 'w') as f:
        f.write(models.crush(2, 2, 1.5, True))
    return p


@pytest.mark.filterwarnings('ignore')
def test_crush_on_1_and_3_threads(deck, threads):
    r"""Tubes with ties and contact: motion, forces and energies have the same bits, and the contact has a force"""
    out = []
    for n in (1, 3):
        threads(n)
        s = _solver(deck)
        y, z = s.X0[:, 1], s.X0[:, 2]
        s.v[:, 1] += torch.where(y < 36., 100., -100.) * torch.sin(math.pi * z / 150.)         # the walls of neighbours, 7 mm apart, meet
        for _ in range(150):
            s.step()
        E = dict(s.E)
        assert s.model.contacts[0]._motion is not None and len(s.model.rigid) == 8
        out.append([s.u, s.th, s.v, s.a, s.fcont, s.rf, torch.tensor([E[k] for k in sorted(E)])] + [torch.as_tensor(t.impulse) for t in s.model.rigid])
    assert float(out[0][4].abs().max()) > 0.
    assert all(torch.equal(a, b) for a, b in zip(*out))


@pytest.mark.filterwarnings('ignore')
def test_tied_pairs_left_out_in_the_search(deck, threads):
    r"""The compiled search with the pairs of the ties gives the lists of the grid search, from which ``TiedPairs.exclude`` takes them afterwards"""
    s = _solver(deck)
    c = s.model.contacts[0]
    assert c.tied_pairs is not None
    X0, u, kz = s.X0.contiguous(), s.u.contiguous(), c._kz
    c.margin = 2.
    for n in (1, 3):
        threads(n)
        for p in c.passes:
            if not (len(p.sec) and len(p.main)):
                continue
            c._broad_fused(p, X0 + u, X0, u)
            a = [t.clone() for t in p._cand32]
            c._kz = type('Grid', (), dict(search=lambda self, *q: -1, __getattr__=lambda self, k: getattr(kz, k)))()
            try:
                c._broad_fused(p, X0 + u, X0, u)
            finally:
                c._kz = kz
            assert len(a[1]) > 1000 and all(torch.equal(x, y) for x, y in zip(a, p._cand32))
            assert torch.equal(a[2].long(), torch.repeat_interleave(torch.arange(len(p.sec)), (a[0][1:] - a[0][:-1]).long()))
            kz.set_tied(*[torch.zeros(0, dtype=torch.int32)] * 2)
            if p.kind == 'ns':
                assert kz.search(p._kidx, X0, u, float(p._rmax), 2. + float(getattr(p, 'xcap', 0.)), 1e-9) > len(a[1])       # the ties take some away


def test_many_prescribed_dofs(threads):
    r"""``predict`` and ``overwrite`` with 15,000 prescribed dofs, one of the groups with a dof twice (the last value counts), against the loop over the dofs one after the other"""
    from crashproof.ext_build import load_ext
    x, g, nn = load_ext('step_cpu'), torch.Generator().manual_seed(3), 6000
    r = lambda *n: torch.rand(*n, generator=g, dtype=torch.float64) - 0.4
    v, a, w, wd, u, th = (r(nn, 3) for _ in range(6))
    fe, fc, fi, me, mc, mi = (r(nn, 3) for _ in range(6))
    m, J, rot, dt, dtavg = r(nn) + 1., r(nn) + 1., torch.ones(nn, dtype=torch.bool), 0.013, 0.012
    pidx = np.sort(np.random.default_rng(1).permutation(6 * nn)[:15000])
    rows = [np.arange(0, 5000), np.arange(5000, 10000), np.arange(9000, 15000), np.array([3, 7, 3, 9])]
    kind, amp, d = [0, 1, 2, 1], [0., 0.7, -0.3, 1.1], [[], [.2, .5], [.1, .3, .4], [.6, .2]]
    val = [r(len(q)).numpy() for q in rows]
    ptr = np.cumsum([0] + [len(q) for q in rows])
    # reference
    v1, w1 = v + dtavg * a, (w + dtavg * wd) * rot[:, None].double()
    V, U = torch.cat([v1, w1], 1).numpy().reshape(-1), torch.cat([u, th], 1).numpy().reshape(-1)
    M = torch.cat([m[:, None].expand(-1, 3), J[:, None].expand(-1, 3)], 1).numpy().reshape(-1)
    F = torch.cat([fe + fc - fi, me + mc - mi], 1).numpy().reshape(-1)
    old, acc = V[pidx].copy(), np.zeros(len(pidx))
    for q, k, b, e, z in zip(rows, kind, amp, d, val):
        for i, y in zip(q, z):
            V[pidx[i]] = 0. if k == 0 else y * b if k == 1 else (y * b - U[pidx[i]]) / dt
            if k:
                acc[i] = y * (e[1] - e[0]) / dt if k == 1 else y * (e[2] - 2. * e[1] + e[0]) / (dt * dt)
    parts = [0., 0.]
    for q, y in zip(pidx, old):
        parts[int(q % 6 >= 3)] += 0.5 * M[q] * (V[q] * V[q] - y * y)
    react = np.zeros(6 * nn)
    react[pidx] = M[pidx] * acc - F[pidx]
    for n in (1, 3):
        threads(n)
        P = x.Presc(pidx.tolist(), np.concatenate(rows).tolist(), np.concatenate(val).tolist(), ptr.tolist(), kind)
        o = [torch.empty(nn, 3, dtype=torch.float64) for _ in range(4)]
        work = x.predict(v, a, w, wd, rot, m, J, u, th, o[0], o[1], dtavg, dt, P, amp)
        assert work == parts[0] + parts[1]
        assert np.array_equal(torch.cat(o[:2], 1).numpy().reshape(-1), V)
        a1, wd1 = a.clone(), wd.clone()
        x.overwrite(fe, fc, fi, me, mc, mi, m, J, a1, wd1, o[2], o[3], dt, P, d)
        A = torch.cat([a, wd], 1).numpy().reshape(-1).copy()
        A[pidx] = acc
        assert np.array_equal(torch.cat([a1, wd1], 1).numpy().reshape(-1), A)
        assert np.array_equal(torch.cat(o[2:], 1).numpy().reshape(-1), react)
