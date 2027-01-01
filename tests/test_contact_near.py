r"""The loops of the contacts on the CPU that leave out the pairs that cannot touch (:mod:`crashproof.explicit.near_contact`)

Each case runs twice, with these loops and with all pairs in every increment (``_LOOPS = ''``). The motion, the stiffnesses and the history must
be the same bit for bit, the sums of the energies to round-off, and most pairs must have been left out. The search of the CPU must give the
candidates of the grid search.
"""
import os
import sys

import numpy as np
import pytest
import torch

import test_edge_contact as edge
import test_fused_contact as cases
import test_fused_contact7 as seven
from crashproof.explicit.contact import Surface
from crashproof.explicit.contact_extra import Lines
from crashproof.explicit.fused_contact import FusedType24, FusedType25, fuse_contacts
from crashproof.explicit.fused_edge import FusedEdgeContact
from crashproof.explicit.increment_penalty import VIS_S
from crashproof.explicit.solver import CrashSolver

HISTORY = ('p0', 'pold', 'kold', 'ft', 'side', 'hseg', 'pshift', 'kimp', 'state')
ENERGIES = ('energy', 'efric', 'wfric', 'edamp', 'eelastic', 'dt_contact')


def same(s, c, t, d, where):
    r"""Solvers ``s``, ``t`` and their contacts ``c``, ``d``: motion and history bit for bit, energies to round-off"""
    for a, b, k in [(s.u, t.u, 'u'), (s.fcont, t.fcont, 'fcont'), (c.stifn, d.stifn, 'stifn'), (c.f_prev, d.f_prev, 'f_prev')] + \
            [(getattr(p, k), getattr(q, k), k) for p, q in zip(c.passes, d.passes) for k in HISTORY if hasattr(p, k)] + \
            [(getattr(c._penalty, k), getattr(d._penalty, k), k) for k in ('cap', 'mass', 'seen', 'slip') if hasattr(c, '_penalty')]:
        assert torch.equal(a, b), (k, where)
    assert c.npairs == d.npairs and c.inc_build == d.inc_build, where
    scale = max(1e-30, abs(d.energy), d.efric, d.edamp, d.eelastic)
    for k in ENERGIES:
        a, b = getattr(c, k), getattr(d, k)
        assert a == b or abs(a - b) <= 1e-11 * (b if k == 'dt_contact' else scale), (k, a, b, where)
    assert np.allclose(c.fn_sum, d.fn_sum, rtol=0, atol=1e-11 * (1e-30 + float(d.f_prev.abs().sum())))


def sheets(cls, n=7, layers=3, solid=False, seed=1, speed=3., **kw):
    r"""Layers of ``n`` x ``n`` separate squares (each a free body of four nodes), with random velocities"""
    r = np.random.default_rng(seed)
    q = np.array([[0., 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
    X, V = [], []
    for k in range(layers):
        for i in range(n):
            for j in range(n):
                X.append(q * 1.3 + [1.15 * i + 0.3 * k, 1.15 * j, 0.35 * k + r.uniform(-.05, .05)])
                V.append(np.tile(r.normal(size=3) * [.4, .4, 1.] * speed - [0, 0, speed * (k - 1)], (4, 1)))
    X, V = np.concatenate(X), np.concatenate(V)
    segs = np.arange(len(X)).reshape(-1, 4)
    s = Surface(segs, thick=0. if solid else 0.12, kseg=3e3)
    return X, V, cls(s, None, **dict(dict(margin=0.4, rebuild_every=0, vis_s=0.1), **kw))


CASES = {
    'friction': (FusedType25, dict(fric=0.3)),
    'jumps': (FusedType25, dict(fric=0.2, penetration_jump=True)),
    'shift': (FusedType25, dict(fric=0.2, penetration_jump=True, jump_shift=True, crossing='passage')),
    'inacti5': (FusedType25, dict(inacti=5, ishape=2)),
    'every20': (FusedType25, dict(rebuild_every=20, margin=None)),
    'solid': (FusedType25, dict(solid=True, fric=0.2)),
    'type24': (FusedType24, dict(solid=True, fric=0.2)),
}


@pytest.mark.parametrize('case', sorted(CASES))
def test_same_as_all_pairs(case):
    r"""Squares that fly through each other: many contacts begin and end"""
    cls, kw = CASES[case]
    law = {k: kw[k] for k in ('penetration_jump', 'jump_shift', 'crossing') if k in kw}
    run = []
    for loops in ('near', ''):
        X, V, c = sheets(cls, **{k: v for k, v in kw.items() if k not in law})
        c.__dict__.update(law, _LOOPS=loops)
        run.append((edge.Points(X, c, mass=0.02, v=V, dt=5e-4), c))
    (s, c), (t, d) = run
    looked, on = [], 0
    for k in range(500):
        s.step()
        t.step()
        if k == 250:                    # somebody else changes the history of an entity without contact, and lets some nodes jump
            for q in (c, d):
                i = int(torch.nonzero(q.passes[0].sel < 0)[0])
                q.passes[0].p0[i] = 0.01
            for x in (s, t):
                x.u = x.u + 0.02 * (torch.arange(x.nn) % 7 == 0)[:, None]
        if k % 10 == 9 or 249 < k < 253:
            same(s, c, t, d, k)
        n = c._kz.near_counts()
        looked.append(n[1] / max(n[0], 1))
        on += c.npairs > 0
    assert on > 100 and c.energy != 0.
    assert np.mean(looked) < 0.8 or kw.get('solid')         # a solid face acts down to its depth: the nodes there stay awake


@pytest.mark.parametrize('name', sorted(cases.CASES))
def test_same_as_all_pairs_in_models(name):
    r"""The models of ``test_fused_contact.py`` in the solver: folds, edges, sliding, deletion, switched times"""
    run = []
    for loops in ('near', ''):
        m = cases.CASES[name]()[0]
        fuse_contacts(m)
        for c in m.contacts:
            c._LOOPS = loops
        run.append((CrashSolver(m), m.contacts[0]))
    (s, c), (t, d) = run
    for k in range(400):
        s.step()
        t.step()
        if k % 40 == 39:
            same(s, c, t, d, k)


def soup(kind, seed=3, copies=1, **kw):
    r"""``lines``: chains of three round lines with random velocities; ``borders``: strips of shells, whose free borders take part; ``copies`` of them side by side"""
    r = np.random.default_rng(seed)
    X, V, e, n = [], [], [], 0
    for _ in range(60):
        a, d = r.uniform(0, 5, 3) * [1, 1, .4], r.normal(size=3)
        d /= np.linalg.norm(d)
        b = np.cross(d, [0.3, 0.5, 0.8])
        if kind == 'lines':
            X.append(a + d * np.arange(4.)[:, None] * .7 + 0.1 * b * (np.arange(4) % 2)[:, None])
            e += [(n + i, n + i + 1) for i in range(3)]
        else:
            x = a + d * np.arange(3.)[:, None] * .8
            X.append(np.concatenate([x, x + 0.7 * b / np.linalg.norm(b)]))
            e += [(n + i, n + i + 1, n + i + 4, n + i + 3) for i in range(2)]
        V.append(np.tile(r.normal(size=3) * 4, (len(X[-1]), 1)))
        n += len(X[-1])
    X, V, e = [x + [20. * k, 0, 0] for k in range(copies) for x in X], V * copies, [tuple(n * k + q for q in x) for k in range(copies) for x in e]
    kw = dict(dict(margin=0.5, rebuild_every=0, vis_s=0.05, fric=0.3), **kw)
    c = FusedEdgeContact(lines=Lines(e, size=0.15, kline=2000.), **kw) if kind == 'lines' else \
        FusedEdgeContact(Surface(np.array(e), thick=0.15, kseg=2e3), **kw)
    return np.concatenate(X), np.concatenate(V), c


@pytest.mark.parametrize('kind, kw', [('lines', {}), ('borders', {}), ('lines', dict(rebuild_every=15, margin=None, fric=0.))])
def test_edges_same_as_all_pairs(kind, kw):
    r"""Chains and strips that hit each other; pairs hand over at the nodes of the chains"""
    run = []
    for loops in ('near', ''):
        X, V, c = soup(kind, **kw)
        c._LOOPS = loops
        run.append((edge.Points(X, c, mass=0.05, v=V, dt=5e-4), c))
    (s, c), (t, d) = run
    looked, on = [], 0
    for k in range(600):
        s.step()
        t.step()
        if k % 10 == 9:
            same(s, c, t, d, k)
            assert c.npassed == d.npassed and abs(c.lost - d.lost) <= 1e-11 * d.lost
        m = len(c.passes[0].cand[0])
        near = c.__dict__.get('_near')
        looked.append(near.x.looked / m if near is not None and m else 0.)
        on += c.npairs
    assert on > 500 and np.mean(looked) < 0.7


LAW = dict(istf=8, penetration_jump='shift', crossing='passage', vis_s=VIS_S)


def _follows(kind):
    r"""Two equal pairs ``(solver, contact)`` whose contact stiffness follows the increment: near pairs, all pairs"""
    run = []
    for loops in ('near', ''):
        X, V, c = sheets(FusedType25, fric=0.2, **LAW) if kind == 'faces' else soup(kind, increment_penalty=True, vis_s=VIS_S)
        c._LOOPS = loops
        run.append((edge.Points(X, c, mass=0.02, v=V, dt=5e-4), c))
    return run


@pytest.mark.parametrize('kind', ['faces', 'lines', 'borders'])
def test_stiffness_that_follows_the_increment(kind):
    r"""The increment drifts and jumps, masses change, faces in contact share the capacity of their nodes; the pairs that cannot touch go on
    sleeping although the stiffnesses are written in every increment with contact"""
    (s, c), (t, d) = _follows(kind)
    looked, on, taken, lowered = [], 0, [], [0]
    share = d._penalty.share

    def counted(passes, *a):
        old = [p.kold.clone() for p in passes]
        share(passes, *a)
        lowered[0] += sum(int((p.kold < q).sum()) for p, q in zip(passes, old))
    d._penalty.share = counted
    for k in range(500):
        for x in (s, t):
            x.dt = 5e-4 * (1. + 0.2 * np.sin(0.02 * k)) * (0.7 if 200 <= k < 260 else 1.)
            if k == 330:
                x.mass = x.mass * (1. + 0.5 * (torch.arange(x.nn) % 5 == 0))
        s.step()
        t.step()
        assert torch.equal(c._penalty.cap, d._penalty.cap)
        taken.append(c._penalty.dt)
        if k % 5 == 4 or k in (200, 260, 330):
            same(s, c, t, d, k)
        if kind == 'faces':
            n = c._kz.near_counts()
            looked.append(n[1] / max(n[0], 1))
        else:
            looked.append(c._near.x.looked / max(1, len(c.passes[0].cand[0])) if c.__dict__.get('_near') is not None else 0.)
        on += c.npairs
    assert on > 500 and len(set(taken)) > 10 and np.mean(looked) < 0.8, (on, np.mean(looked))
    assert lowered[0] > 50 or kind != 'faces', lowered


class Both(edge.Points):
    r"""Points under the faces and the borders of one surface, as the deck reader makes the general contact: contact points inside the borders, capacity of the nodes shared"""

    def __init__(self, loops, seed=3, copies=1, **kw):
        X, V, ce = soup('borders', seed, copies=copies, increment_penalty=True, vis_s=VIS_S, partner='faces', margin=0.3)
        ct = FusedType25(ce.surface, None, fric=0.2, margin=0.3, rebuild_every=0, border='inside', name='faces', **LAW)
        super().__init__(X * [.6, .6, 1.], ct, v=V, **kw)
        self.model.contacts.append(ce)
        ce.setup(self)
        for c in self.model.contacts:
            c._LOOPS = loops

    def step(self):
        self.v = self.v + self.dt * self.a
        self.u = self.u + self.dt * self.v
        self.fcont = torch.zeros_like(self.X0)
        for c in self.model.contacts:
            c.forces(self, self.dt)
        self.a = self.fcont / self.mass[:, None]
        self.t += self.dt
        self.inc += 1


def _lowered(share, low):
    r"""``share`` of the capacities, which counts the pairs of nodes and of edges that it makes softer"""
    def counted(passes, solver, dt, total=None, edges=()):
        old = [p.kold.clone() for p in passes], [c.passes[0].state[:, 2].clone() for c in edges]
        share(passes, solver, dt, total, edges)
        low[0] += sum(int((p.kold < q).sum()) for p, q in zip(passes, old[0]))
        low[1] += sum(int((c.passes[0].state[:, 2] < q).sum()) for c, q in zip(edges, old[1]))
    return counted


def test_faces_and_borders_with_a_shared_capacity():
    r"""``border='inside'`` and ``partner`` together: overloaded nodes, an increment that drifts and jumps, other masses, a state written by somebody else.
    The sharing writes to the pairs of edges with a force in every increment, and the others sleep on"""
    s, t = (Both(q, mass=0.02, dt=2.5e-4) for q in ('near', ''))
    assert s.model.contacts[0].passes[0].host is not None
    low, looked, on = [0, 0], [], [0, 0]
    t.model.contacts[0]._penalty.share = _lowered(t.model.contacts[0]._penalty.share, low)
    for k in range(500):
        for x in (s, t):
            x.dt = 2.5e-4 * (1. + 0.2 * np.sin(0.02 * k)) * (0.7 if 200 <= k < 260 else 1.)
            if k == 330:
                x.mass = x.mass * (1. + 0.5 * (torch.arange(x.nn) % 5 == 0))
            if k == 380:
                p = x.model.contacts[1].passes[0]
                p.state[int(torch.nonzero(p.state[:, 1] > 0)[0]), 1] *= 1.5
        s.step()
        t.step()
        c, e = s.model.contacts
        for a, b in zip(s.model.contacts, t.model.contacts):
            if k % 5 == 4 or k in (200, 260, 330, 380):
                same(s, a, t, b, k)
            for x, y in [(a._penalty.cap, b._penalty.cap)] + [(getattr(a.passes[0], q), getattr(b.passes[0], q)) for q in ('ks', 'km')]:
                assert torch.equal(x, y), k
        n = c._kz.near_counts()
        m = e._near.x.looked if e.__dict__.get('_near') is not None else 0
        if k == 380:
            assert m == len(e.passes[0].cand[0])            # a foreign hand wakes all
        looked.append((n[1] / max(n[0], 1), m / max(1, len(e.passes[0].cand[0]))))
        on = [i + j.npairs for i, j in zip(on, (c, e))]
    assert min(on) > 500 and min(low) > 50, (on, low)
    assert max(np.mean(looked, 0)) < 0.6, np.mean(looked, 0)


@pytest.mark.parametrize('kind', ['faces', 'edges'])
def test_sleeping_pair_wakes_with_the_new_stiffness(kind):
    r"""Two bodies approach each other asleep, the increment halves, then they touch: with four times the stiffness, as with all pairs"""
    run = []
    for loops in ('near', ''):
        if kind == 'faces':
            q = np.array([[0., 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
            X = np.concatenate([q, q * 0.8 + [.1, .1, 0.5]])
            c = FusedType25(Surface(np.arange(8).reshape(2, 4), thick=0.1, kseg=1.), None, margin=1., rebuild_every=0, **LAW)
        else:
            X = np.array([[-1., 0, 0], [1, 0, 0], [0, -1, 0.5], [0, 1, 0.5]])
            c = FusedEdgeContact(lines=Lines([(0, 1), (2, 3)], size=0.1, kline=1.), margin=1., rebuild_every=0, increment_penalty=True, vis_s=VIS_S)
        c._LOOPS = loops
        v = np.zeros_like(X)
        v[len(X) // 2:, 2] = -10.
        run.append((edge.Points(X, c, mass=0.02, v=v, dt=1e-3), c))
    (s, c), (t, d) = run
    looked = lambda: c._kz.near_counts()[1] if kind == 'faces' else c._near.x.looked
    asleep, first = 0, None
    for k in range(120):
        for x in (s, t):
            x.dt = 1e-3 if k < 10 else 5e-4
        s.step()
        t.step()
        same(s, c, t, d, k)
        if 5 < k < 15:
            asleep += looked() == 0
        if first is None and c.npairs:
            first = k
    assert asleep == 9 and first > 30
    k4 = c._penalty.cap[0]
    assert float(k4) == pytest.approx(0.02 / 2.64 / 5e-4 ** 2) and float(c.passes[0].ks[0]) == pytest.approx(float(k4) * c._penalty.factor)


def _decomposed(rank, path, inc):
    r"""The assembly of the next test in one process of two, with the pairs of edges that can touch and with all, and from restart files; process 0 writes the gathered fields"""
    from crashproof.explicit.distributed import DistributedSolver
    from crashproof.explicit.restart import load_restart, rank_path, save_restart
    torch.set_default_dtype(torch.float64)
    out = {}
    for loops in ('near', ''):
        s = DistributedSolver(_assembly(None), fuse='all')
        ct, ce = s.shared.model.contacts                    # those of the faces are divided and look at all pairs
        assert ct._load_total is not None and ct.border == 'inside' and ce.partner == ct.name
        ce._LOOPS = loops
        low, looked = [0, 0], []
        ct._penalty.share = _lowered(ct._penalty.share, low)
        for k in range(inc):
            if k == inc // 2 and loops == 'near':
                save_restart(s, rank_path(path + '.pt'))
            s.step()
            if ce.__dict__.get('_near') is not None:
                looked.append(ce._near.x.looked / max(1, len(ce.passes[0].cand[0])))
        assert min(low) > 0 and bool(looked) == (loops == 'near'), (low, len(looked))
        out['mine'] = np.array(int(ct._penalty.seen.sum()))
        if loops == 'near':                                 # the second half once more, from the files of both processes
            r = DistributedSolver(_assembly(None), fuse='all')
            load_restart(r, rank_path(path + '.pt'))
            assert r.inc == inc // 2
            for _ in range(inc - r.inc):
                r.step()
            for c, d in zip(s.shared.model.contacts, r.shared.model.contacts):
                for k in ('seen', 'slip', 'cap', 'mass'):
                    assert torch.equal(getattr(c._penalty, k), getattr(d._penalty, k)), k
                assert torch.equal(c.f_prev, d.f_prev)
            assert torch.equal(r.u, s.u) and torch.equal(r.v, s.v) and torch.equal(ce.passes[0].state, d.passes[0].state)
        q = s.gather_nodal(('u', 'v')) or {}
        out.update({loops + 'n:' + k: v for k, v in q.items()})
        p = ce.passes[0]
        out.update({loops + k: v.numpy() for k, v in dict(state=p.state, ks=p.ks, f=ce.f_prev, cap=ct._penalty.cap).items()})
        out[loops + 'looked'], out[loops + 'pairs'] = np.mean(looked or [1.]), np.array([ct.npairs, ce.npairs])
    np.savez('%s.%d.npz' % (path, rank), **out)


def test_shared_capacity_in_two_processes(tmp_path):
    r"""Every process has all pairs of edges and a part of those of the faces: near pairs and all pairs give the same bits in both, and one process the same to round-off"""
    from crashproof.explicit import distributed as D
    try:
        D.spawn(_ping, 2, timeout=600.)
    except (OSError, RuntimeError, AttributeError) as e:
        pytest.skip('no processes on this machine: %s' % e)
    inc = 160
    D.spawn(_decomposed, 2, (str(tmp_path / 'd'), inc), threads=1)
    a, b = (dict(np.load(str(tmp_path / ('d.%d.npz' % r)))) for r in (0, 1))
    for q in (a, b):
        same_bits = [k for k in q if k.startswith('near') and k != 'nearlooked']
        assert len(same_bits) >= 5
        for k in same_bits:
            assert np.array_equal(q[k], q[k[4:]]), k
        assert q['nearlooked'] < 0.8, q['nearlooked']
    assert np.array_equal(a['state'], b['state']) and a['pairs'][1] > 0
    assert a['mine'] + b['mine'] > 0
    s = CrashSolver(_assembly('near'), device_time=False)
    for _ in range(inc):
        s.step()
    assert np.abs(s.u.numpy() - a['n:u']).max() < 1e-9 * np.abs(a['n:u']).max()


def _ping(rank):
    torch.distributed.all_reduce(torch.ones(1))


def _assembly(loops, dt=None):
    r"""The assembly of the matrix with the contact of the deck reader; ``loops``: None for blocks and contacts that are not compiled yet"""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'verif', 'crash', 'matrix'))
    import matrix
    import models
    import ways
    m = ways.new({**matrix.BASE, 'contact': 'increment', 'load': 'pressure', 'dt': dt}, 'torch' if loops is None else 'compiled', end=2. * models.T)
    for c in m.contacts if loops is not None else ():
        c._LOOPS = loops
    return m


@pytest.mark.parametrize('dt', [None, 'nodal'])
def test_law_of_the_increment_in_the_solver_with_a_restart(dt, tmp_path):
    r"""Faces and borders of an assembly with the law of the deck reader: near pairs, all pairs, and near pairs that continue from a restart file"""
    from crashproof.explicit.restart import load_restart, save_restart

    def new(loops):
        m = _assembly(loops, dt)
        assert [type(c) for c in m.contacts] == [FusedType25, FusedEdgeContact]
        assert m.contacts[0].border == 'inside' and m.contacts[1].partner == m.contacts[0].name
        return CrashSolver(m, device_time=False)

    def equal(a, b, k):
        for c, d in zip(a.model.contacts, b.model.contacts):
            same(a, c, b, d, k)
            for x, y in [(c._penalty.cap, d._penalty.cap)] + [(getattr(p, q), getattr(o, q)) for p, o in zip(c.passes, d.passes) for q in ('ks', 'km')]:
                assert torch.equal(x, y), k
    s, t, r, on, after, low = new('near'), new(''), None, 0, 0, [0, 0]
    t.model.contacts[0]._penalty.share = _lowered(t.model.contacts[0]._penalty.share, low)
    for k in range(270):
        s.step()
        t.step()
        n = [c.npairs for c in s.model.contacts]
        on += n[0]
        if r is None and on > 60 and min(n) > 0:            # in the middle of the contact of faces and borders
            save_restart(s, str(tmp_path / 'r.pt'))
            r = new('near')
            load_restart(r, str(tmp_path / 'r.pt'))
        elif r is not None:
            r.step()
            assert torch.equal(r.u, s.u) and torch.equal(r.fcont, s.fcont), k
            equal(r, t, k)
            after += min(n)
        if k % 10 == 9:
            equal(s, t, k)
    assert after > 50 and min(low) > 0, (after, low)


def _both_ways(penalty, count):
    r"""``share`` in torch, then once more from the same arrays compiled: the same stiffnesses and penetrations to round-off, the same pairs seen"""
    share = penalty.share

    def twice(passes, solver, dt, total=None, edges=()):
        arrays = [q for p in passes for q in (p.pold, p.kold)] + [c.passes[0].state for c in edges]
        old, kept = [q.clone() for q in arrays], (penalty.seen.clone(), penalty.slip.clone())
        new = torch.cat([kept[0].new_ones(0)] + [(p.pold > 0) & (p.hseg >= 0) for p in passes]) if passes else kept[0]
        count[2] += int(((new > 0) & (kept[0] == 0)).sum()) if passes and len(kept[0]) == len(new) else 0
        penalty.compiled = False
        share(passes, solver, dt, total, edges)
        ref, seen, slip = [q.clone() for q in arrays], penalty.seen, penalty.slip
        for q, x in zip(arrays, old):
            q.copy_(x)
        penalty.seen, penalty.slip, penalty.compiled = kept + (True,)
        share(passes, solver, dt, total, edges)
        for q, x, y in zip(arrays, ref, old):
            assert float((q - x).abs().max() if len(q) else 0.) <= 1e-13 * float(x.abs().max() if len(q) else 0.)
            assert torch.equal(q != y, x != y)
        assert torch.equal(penalty.seen, seen) and torch.equal(penalty.slip, slip) and not penalty._loops.load.any()
        n = penalty._loops.x.counts()
        count[0], count[1] = count[0] + n[0], count[1] + n[1]
    penalty.share = twice


def test_compiled_sharing_is_that_of_torch():
    r"""Nodes, borders and both together: every sharing of 400 increments in torch and compiled"""
    count = [0, 0, 0]
    s = Both('near', mass=0.02, dt=2.5e-4)
    _both_ways(s.model.contacts[0]._penalty, count)
    for k in range(400):
        s.dt = 2.5e-4 * (1. + 0.2 * np.sin(0.02 * k)) * (0.7 if 200 <= k < 260 else 1.)
        s.step()
    assert min(count) > 100, count
    for kind in ('faces', 'lines', 'borders'):
        (s, c), _ = _follows(kind)
        count = [0, 0, 0]
        _both_ways(c._penalty, count)
        for k in range(400):
            s.step()
        assert count[kind != 'faces'] > 100, (kind, count)


def _new_pairs(c):
    r"""Number of nodes in contact that the next sharing meets for the first time"""
    on = torch.cat([(p.pold > 0) & (p.hseg >= 0) for p in c.passes])
    return int((on & (c._penalty.seen == 0)).sum()) if len(c._penalty.seen) == len(on) else 0


@pytest.mark.parametrize('ways', ['torch', 'compiled', 'torch to compiled'])
def test_restart_between_the_first_two_increments_of_a_pair(ways, tmp_path):
    r"""What a new pair gets back in its second increment hangs on ``seen`` and on the ``slip`` of the increment before, here with increments that the caller cuts. The continued run has the same
    bits (from torch to compiled: round-off), and another motion without the two arrays"""
    from crashproof.explicit.restart import load_restart, save_restart

    def new(way):
        return CrashSolver(_assembly(None if way == 'torch' else 'near'), device_time=False)

    def step(x, k):
        x.step(x.next_dt() * (1., 0.6, 0.85)[k % 3])
    first, last = ways.split(' to ')[0], ways.split(' to ')[-1]
    s, runs, file = new(first), [], str(tmp_path / 'r.pt')
    for k in range(260):
        step(s, k)
        for r, start, kept in runs:
            if k <= start + 12:
                step(r, k)
                off = float((r.u - s.u).abs().max() / s.u.abs().max())
                if not kept:
                    apart = max(apart, off)
                elif first == last:
                    assert torch.equal(r.u, s.u) and torch.equal(r.fcont, s.fcont), k
                    for c, d in zip(r.model.contacts, s.model.contacts):
                        for q in ('seen', 'slip', 'cap', 'mass'):
                            assert torch.equal(getattr(c._penalty, q), getattr(d._penalty, q)), (q, k)
                else:
                    assert off < 1e-10, (off, k)
        c = s.model.contacts[0]
        if len(runs) < 6 and _new_pairs(c) and (not runs or k > runs[-1][1] + 12):
            save_restart(s, file)
            for kept in (True, False):
                r = new(last)
                load_restart(r, file)
                if kept:
                    runs.append((r, k, True))
                else:
                    r.model.contacts[0]._penalty.seen.fill_(1.)
                    runs.append((r, k, False))
            apart = 0. if len(runs) == 2 else apart
    assert len(runs) == 6 and apart > 1e-9, (len(runs), apart)


@pytest.mark.parametrize('contact', ['type25', 'edges', 'shared'])
def test_threads(contact):
    r"""Nothing depends on the number of threads, the energies included. ``shared``: nodes and borders that share the capacity of the nodes, enough of them for several threads"""
    out, n = [], torch.get_num_threads()
    try:
        for k in (1, 3):
            torch.set_num_threads(k)
            if contact == 'shared':
                s = Both('near', mass=0.02, dt=2.5e-4, copies=12)
                c = s.model.contacts[0]
            else:
                X, V, c = sheets(FusedType25, n=20, layers=3, fric=0.2) if contact == 'type25' else soup('lines')
                s = edge.Points(X, c, mass=0.02, v=V, dt=5e-4)
            most = 0
            for _ in range(120):
                s.step()
                most = max(most, c._penalty._loops.x.counts()[0] if contact == 'shared' else 0)
            assert c.energy != 0. and (most > 256 or contact != 'shared'), most        # PAIRS_PAR of fex_contact_share.cpp
            cs = s.model.contacts if contact == 'shared' else [c]
            out.append([s.u] + [q for c in cs for q in [c.stifn, c.fn_sum] + [torch.tensor(getattr(c, q)) for q in ENERGIES]])
            if contact == 'shared':
                out[-1] += [cs[1].passes[0].state, cs[0]._penalty.seen, cs[0]._penalty.slip]
    finally:
        torch.set_num_threads(n)
    assert all(torch.equal(a, b) for a, b in zip(*out))


def _both_searches(c, s, margin):
    r"""Candidate lists ``(cptr, cj)`` of every pass by the search of the CPU and by the grid search that a GPU uses"""
    X0, u, out = s.X0.contiguous(), s.u.contiguous(), []
    c.margin, kz = margin, c._kz
    for p in c.passes:
        if len(p.sec) and len(p.main):
            n = kz.search(p._kidx, X0, u, float(p._rmax), margin + float(getattr(p, 'xcap', 0.)), 1e-9)
            assert n >= 0
            a, b = torch.zeros(len(p.sec) + 1, dtype=torch.int32), torch.zeros(n, dtype=torch.int32)
            kz.found(a, b)
            c._kz = type('Grid', (), dict(search=lambda self, *q: -1, __getattr__=lambda self, k: getattr(kz, k)))()
            try:
                c._broad_fused(p, X0 + u, X0, u)
            finally:
                c._kz = kz
            if getattr(c, 'tied_pairs', None) is None:
                assert torch.equal(a, p._cand32[0]) and torch.equal(b, p._cand32[1]), (p.kind, margin)
            out.append(n)
    return out


@pytest.mark.parametrize('name', sorted(cases.CASES) + sorted(seven.CASES))
def test_search_finds_the_same_pairs(name):
    r"""The search from the main entities gives the candidates of the grid search, for small and large margins, before and after a motion"""
    m = (cases.CASES.get(name) or seven.CASES[name])()[0]
    fuse_contacts(m)
    s, found = CrashSolver(m), 0
    for steps in (3, 150):
        for _ in range(steps):
            s.step()
        for c in m.contacts:
            for margin in (1e-3, 0.3, 30.):
                found += sum(_both_searches(c, s, margin))
    assert found


@pytest.mark.parametrize('threads', [1, 3])
def test_search_with_faces_of_many_sizes(threads):
    r"""Solid faces from 0.03 to 30 in size, with a depth of half their size, and shell faces of the same sizes: the lists of the
    two searches agree, and a coordinate that is not finite is left to the grid search"""
    r = np.random.default_rng(5)
    size = 10. ** r.uniform(-1.5, 1.5, 300)
    q = np.array([[0., 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
    X = np.concatenate([(q * a) @ np.linalg.qr(r.normal(size=(3, 3)))[0] + r.uniform(-20, 20, 3) for a in size])
    seg, n = np.arange(len(X)).reshape(-1, 4), torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        for thick, cls in ((0., FusedType25), (0., FusedType24), (0.1, FusedType25)):
            c = cls(Surface(seg, thick=thick, kseg=1.), None, margin=0.5, rebuild_every=0)
            s = edge.Points(X, c)
            assert sum(_both_searches(c, s, 0.5)) > 200
            assert min(_both_searches(c, s, 8.)) > 1000
        s.u[7, 1] = float('nan')
        assert c._kz.search(0, s.X0, s.u, 1., 0.5, 1e-9) == -1
    finally:
        torch.set_num_threads(n)


def test_candidates_without_a_reset_are_refused():
    r"""The sleeping pairs have a number per candidate: another list without ``near_reset`` is an error, not a read beyond the numbers of the old one"""
    s = CrashSolver(_assembly('near'), device_time=False)
    for _ in range(3):
        s.step()
    c = next(c for c in s.model.contacts if hasattr(c, '_kz'))
    p = c.passes[0]
    cptr, cj, ci = (t.clone() for t in p._cand32)
    assert len(cj)
    cptr[-1] -= 1
    c._kz.set_candidates(p._kidx, cptr, cj, ci)
    with pytest.raises(RuntimeError, match='near_reset'):
        s.step()
    c._kz.near_reset()
    s.step()
