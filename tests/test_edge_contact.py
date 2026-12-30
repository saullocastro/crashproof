r"""Contact between edges with a memory per pair (:mod:`crashproof.explicit.edge_contact`), torch and compiled

Two crossing plates or beams have no node near a face, so only the edges carry the contact. Known answers: the momentum, the energy, the side
on which the bodies stay, the penetration under a constant force and the friction force. The comparison with Abaqus is
``verif/crash/edge_contact``.
"""
import math
import os
import sys
import warnings

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'verif', 'crash', 'edge_contact'))
import edge_compare as compare  # noqa: E402
import edge_decks as decks  # noqa: E402
import erosion  # noqa: E402

from crashproof.explicit.contact import Surface  # noqa: E402
from crashproof.explicit.contact_audit import ContactAudit  # noqa: E402
from crashproof.explicit.contact_extra import Lines  # noqa: E402
from crashproof.explicit.edge_contact import EdgeContact  # noqa: E402
from crashproof.explicit.fused_edge import FusedEdgeContact  # noqa: E402

CLASSES = [EdgeContact, FusedEdgeContact]


class Points:
    r"""Nodes with masses that move under nodal forces and contacts alone (the part of a solver that a contact reads)"""

    def __init__(self, X, contact, mass=1., v=None, dt=1e-3):
        t = lambda a: torch.as_tensor(np.asarray(a, float), dtype=torch.float64)
        self.X0, self.nn, self.dev, self.dtype, self.t, self.inc = t(X), len(X), torch.device('cpu'), torch.float64, 0., 0
        self.u, self.v = torch.zeros_like(self.X0), torch.zeros_like(self.X0) if v is None else t(v)
        self.mass = torch.full((self.nn,), float(mass), dtype=torch.float64)
        self.fcont, self.fext, self.free = torch.zeros_like(self.X0), torch.zeros_like(self.X0), torch.ones_like(self.X0)
        self.model = type('M', (), dict(rigid=[], contacts=[contact], blocks=[]))()
        self.c, self.dt, self.a = contact, dt, torch.zeros_like(self.X0)
        contact.setup(self)

    def step(self):
        self.v = self.v + self.dt * self.a
        self.u = self.u + self.dt * self.v
        self.fcont = torch.zeros_like(self.X0)
        self.c.forces(self, self.dt)
        self.a = (self.fcont + self.fext) / self.mass[:, None] * self.free
        self.t += self.dt
        self.inc += 1

    @property
    def x(self):
        return self.X0 + self.u


def lines(cls, n=6, kink=0., **kw):
    r"""A chain of ``n`` round lines along x (node y shifted by ``kink`` in turn) and one line across it above; radius 0.1"""
    a = np.arange(n + 1.)
    X = np.concatenate([np.stack([a, 0. * a, kink * (np.arange(n + 1) % 2)], 1), [[0.4, -1., 0.15], [0.4, 1.3, 0.15]]])
    e = [(i, i + 1) for i in range(n)] + [(n + 1, n + 2)]
    return X, cls(lines=Lines(e, size=0.2, kline=2000.), margin=0.3, **dict(dict(vis_s=0.), **kw))


@pytest.mark.parametrize('cls', CLASSES)
@pytest.mark.parametrize('fric', [0., 0.3])
def test_slides_over_the_ends_of_edges(cls, fric):
    r"""A line pushed by a constant force slides over five edges: the penetration stays F / k, the friction force mu F, no energy is lost"""
    X, c = lines(cls, fric=fric)
    F = 20.
    p0 = F / 1000.                                          # k = 2000 / 2
    s = Points(X, c, mass=1., dt=2e-3)
    s.free[:-2] = 0.
    s.free[-2:, :2] = 0.                                    # only the height of the upper line is free
    s.u[-2:, 2] = 0.05
    s.fext[-2:, 2] = torch.tensor([-F * 1.3 / 2.3, -F / 2.3], dtype=torch.float64)
    for _ in range(3000):                                   # to rest, with damping
        s.v[-2:, 2] *= 0.98
        s.step()
    assert 0.2 - float((1.3 * s.x[-2, 2] + s.x[-1, 2]) / 2.3) == pytest.approx(p0, rel=1e-4)     # the line tilts as it settles: second order
    s.v[:] = 0.
    s.v[-2:, 0] = 1.
    low, high, ft, seen = [], [], [], set()
    for _ in range(2250):                                   # 4.5 long: from the first edge to the fifth
        s.step()
        z = 0.2 - (1.3 * s.x[-2, 2] + s.x[-1, 2]) / 2.3
        low.append(float(z))
        ft.append(float(c.ft_sum[0]))
        p = c.passes[0]
        on = p.state[:, 1] > 0
        assert c.npairs == int(on.sum()) >= 1
        seen |= set(p.cand[0][on].tolist())
    assert seen >= {0, 1, 2, 3, 4} and c.lost == 0.
    assert np.abs(np.array(low) - p0).max() < 1e-3 * p0
    if fric:
        assert abs(ft[-1]) == pytest.approx(fric * F, rel=1e-2)
        assert c.efric == pytest.approx(fric * F * 4.5, rel=2e-2)


@pytest.mark.parametrize('cls', CLASSES)
def test_convex_kinks_keep_the_side(cls):
    r"""Over the kinks of a zigzag line the pair changes at every node and stays on its side; the energy balance closes"""
    X, c = lines(cls, kink=0.06)
    s = Points(X, c, dt=1e-3)
    s.free[:-2] = 0.
    s.free[-2:, :2] = 0.
    s.u[-2:, 2] = 0.11
    s.fext[-2:, 2] = torch.tensor([-5. * 1.3 / 2.3, -5. / 2.3], dtype=torch.float64)
    s.v[-2:, 0] = 2.
    for _ in range(2200):
        s.step()
        assert float(s.x[-1, 2]) > 0.15
    assert c.npairs or float(s.x[-1, 2]) > 0.2
    assert abs(c.energy - c.eelastic) < 2e-3 * 5. * 0.06 + 0.02 * c.eelastic + c.lost


@pytest.mark.parametrize('cls', CLASSES)
@pytest.mark.parametrize('case', ['cross', 'parallel'])
def test_elastic_impact(cls, case):
    r"""Two free lines of equal mass exchange their velocities, crossed and parallel"""
    X = [[-1., 0., 0.], [1., 0., 0.]] + ([[0., -1., 0.3], [0., 1., 0.3]] if case == 'cross' else [[-1., 0., 0.3], [1., 0., 0.3]])
    c = cls(lines=Lines([(0, 1), (2, 3)], size=0.2, kline=2000.), vis_s=0.)
    s = Points(X, c, v=[[0, 0, 0], [0, 0, 0], [0, 0, -1.], [0, 0, -1.]], dt=1e-3)
    for _ in range(400):
        s.step()
        assert float((s.x[2:, 2] - s.x[:2, 2]).min()) > 0.1
    np.testing.assert_allclose(s.v[:, 2], [-1., -1., 0., 0.], atol=2e-2)
    assert float(s.v[:, 2].sum()) == pytest.approx(-2., abs=1e-12) and c.npairs == 0
    assert abs(c.energy) < 0.02


@pytest.mark.parametrize('cls', CLASSES)
def test_borders_without_gap_do_not_pass(cls):
    r"""Two plates on their edges: a border has no extent in its plane, so the pair begins with the passage and is pushed back

    The gap across the plates, half the thickness each, is that of plates that lie flat on each other at a corner."""
    X = np.array([[-5., 0, 0], [5., 0, 0], [5., 0, -10], [-5., 0, -10], [0.3, -5., .05], [0.3, 5., .05], [0.3, 5., 10.], [0.3, -5., 10.]])
    v = np.zeros((8, 3))
    v[4:, 2] = -10.
    out = []
    for on in (True, False):
        c = cls(Surface([(0, 1, 2, 3), (4, 5, 6, 7)], thick=1., kseg=5e4), vis_s=0., borders=on, angle=None if on else 90.)
        s = Points(X, c, v=v, dt=2e-4)
        low = 1.
        for _ in range(150):
            s.step()
            low = min(low, float(s.x[4, 2] - s.x[0, 2]))
        out.append((low, c.npassed, float(s.v[4, 2] - s.v[0, 2])))
    assert out[0][0] > -0.2 and out[0][1] == 1 and out[0][2] > 1.
    assert out[1] == (pytest.approx(0.05 - 0.3, abs=1e-9), 0, -10.)


def test_edges_that_do_not_take_part():
    r"""Common nodes, close edges of one mesh, secondary against secondary edges, solids; the criteria choose the edges"""
    X, Q = decks.sheet(decks.roof(35.), 20., 4)
    s = Surface(Q, thick=1., kseg=1.)
    n = lambda **k: Points(X, EdgeContact(Surface(Q, thick=1., kseg=1.), margin=50., **k)).c.passes[0]
    p = n()
    border = p.level > 0
    assert int(border.sum()) == 12 and bool((p.round[border] == 0).all())
    s.setup(torch.as_tensor(X))
    assert int((n(angle=40.).level > 0).sum()) == 12 and int((n(angle=30.).level > 0).sum()) == 16
    assert int((n(angle=40., angle2=30.).level == 2).sum()) == 4 and int((n(angle=0.).level > 0).sum()) == len(p.sec)
    c = Points(X, EdgeContact(Surface(Q, thick=1., kseg=1.), angle=40., angle2=30., margin=50.))
    c.step()
    i, j = c.c.passes[0].cand
    q = c.c.passes[0]
    assert len(i) and bool((i < j).all()) and not bool(((q.level[i] == 2) & (q.level[j] == 2)).any())
    assert not any(set(a) & set(b) for a, b in zip(q.sec[i].tolist(), q.main[j].tolist()))
    solid = Points(X, EdgeContact(Surface(Q, thick=0., kseg=1.)))
    assert int((solid.c.passes[0].level > 0).sum()) == 0
    with pytest.raises(ValueError, match='angle2'):
        EdgeContact(s, angle2=20.)
    with pytest.raises(ValueError, match='surface or lines'):
        EdgeContact()


@pytest.mark.parametrize('cls', CLASSES)
def test_new_borders_after_a_deletion(cls):
    r"""An edge between two segments becomes a border when one of them dies, and leaves the contact with the second one"""
    X, Q = decks.sheet(decks.wall(), 20., 2)
    blk = type('B', (), dict(active=torch.ones(2, dtype=torch.bool)))()
    c = cls(Surface(Q, thick=1., kseg=1., elements=[(blk, np.arange(2), np.arange(2))]))
    s = Points(X, c)
    p = c.passes[0]
    mid = [k for k, e in enumerate(p.sec.tolist()) if set(e) == {1, 4}][0]
    s.step()
    assert int((p.level > 0).sum()) == 6 and int(p.level[mid]) == 0
    blk.active[0] = False
    s.step()
    assert int((p.level > 0).sum()) == 4 and int(p.level[mid]) == 1 and int(p.round[mid]) == 0
    blk.active[1] = False
    s.step()
    assert int((p.level > 0).sum()) == 0


@pytest.mark.parametrize('case', ['tubes45', 'slide45', 'angles_deg20'])
def test_compiled_equals_torch(case):
    r"""Displacements, energies and counters of the compiled contact equal those of torch to round-off"""
    r = []
    for fused in (False, True):
        def law(m):
            if fused:
                m.contacts[1].__class__ = FusedEdgeContact
        text = decks.cases()[case]().replace(', 0.002\n', ', 0.0005\n').replace(', 0.0015\n', ', 0.0004\n').replace(', 0.0012\n', ', 0.0006\n')
        s, _, E = compare.run(text, law=law)
        r.append((s.u, E[-1], s.model.contacts[1]))
    (ua, Ea, a), (ub, Eb, b) = r
    assert a.energy > 0 and type(b) is FusedEdgeContact and a.npassed == b.npassed
    assert float((ua - ub).abs().max()) < 1e-10 * float(ua.abs().max())
    np.testing.assert_allclose(Ea, Eb, rtol=1e-9, atol=1e-9 * abs(Ea).max())
    for k in ('energy', 'edamp', 'efric', 'wfric', 'lost', 'eelastic'):
        assert getattr(a, k) == pytest.approx(getattr(b, k), rel=1e-7, abs=1e-9 * a.energy)


def test_channels_do_not_pass_as_in_abaqus():
    r"""Free edges of two open channels: without edges they pass (14.4), with edges they stop each other as
    in Abaqus (5.26 and 9.74; 3.4 and 11.6 with the softer limit 0.1 of the pair stiffness, which makes the impact longer)"""
    (s0, H0, E0), (s1, H1, E1) = compare.run(decks.tubes(), True, contact_edges=False), compare.run(decks.tubes(), True)
    assert H0['U_B'][-1, 3] < -14. and H1['U_B'][-1, 3] == pytest.approx(-5.26, abs=0.5) and H1['U_A'][-1, 3] == pytest.approx(-9.74, abs=0.5)
    assert s1.momentum_error < 1e-12 and np.abs(E1[:, 4] / E1[0, 4] - 1).max() < 5e-3


# mean u_z (mm) and v_z (mm/s) of the plates at the end, Abaqus/Explicit 2021
ERODED = {'erosion_folds': dict(F=(-8., -5000.), N=(-2.45, -1034.), E=(-8., -5000.), G=(4.41, 4577.), P=(3.42, 4546.)), 'erosion_nodes': dict(N=(-8., -5000.))}


@pytest.mark.parametrize('case', list(ERODED))
def test_deleted_elements_as_in_abaqus(case):
    r"""Faces and edges of deleted elements leave the contact, no border appears beside them, a fold stays with one flank, and the nodes stay
    unless the deck asks for ``NODAL EROSION=YES`` (deck of ``verif/crash/edge_contact/erosion.py``)"""
    s, H = erosion.run(erosion.deck(erosion.VARIANTS[case]))
    assert min(int(b.active.sum()) for b in s.model.blocks) == 0          # all weak elements are gone
    for name, (u, v) in ERODED[case].items():
        assert H[name][-1, 1] == pytest.approx(u, abs=0.25) and H[name][-1, 2] == pytest.approx(v, abs=250.), name


@pytest.mark.parametrize('lines, stay', [([], True), (['*CONTACT CONTROLS ASSIGNMENT, NODAL EROSION=NO'], True), ([erosion.CONTROLS], False)])
def test_reader_maps_the_deletion(lines, stay, tmp_path):
    r"""``NODAL EROSION`` and the deletion of faces and edges reach both contacts"""
    c, e = read(erosion.deck(lines), tmp_path).contacts
    assert c.idel == e.idel == 1 and c.node_erosion is not stay and not e.new_borders


def test_deleted_elements_compiled():
    r"""The deletion of faces with the nodes kept: compiled equal to torch"""
    a, b = (erosion.run(erosion.deck(T=5e-4), compiled=k)[0] for k in (False, True))
    assert [type(c).__name__ for c in b.model.contacts] == ['FusedType25', 'FusedEdgeContact']
    assert a.model.contacts[0].energy > 0 and float((a.u - b.u).abs().max()) < 1e-9


def read(text, tmp_path, **kw):
    from crashproof.explicit.from_abaqus import AbaqusWarning, model_from_abaqus
    f = tmp_path / 'job.inp'
    f.write_text(text)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', AbaqusWarning)
        return model_from_abaqus(str(f), **kw)


@pytest.mark.parametrize('line, want', [
    (None, (None, None, True, False)), (' , PERIMETER EDGES', (None, None, True, False)), (' , NO FEATURE EDGES', (None, None, False, False)),
    (' , 20.', (20., None, True, False)), (' , 40., 30., , CURRENT', (40., 30., True, True)), (' , 40., ALL REMAINING EDGES', (40., 0., True, False))])
def test_reader_maps_the_criteria(tmp_path, line, want):
    m = read(decks.angles([decks.EDGE, line] if line else []), tmp_path)
    c = [q for q in m.contacts if isinstance(q, EdgeContact)]
    if want[:3] == (None, None, False):
        assert not c
    else:
        assert (c[0].angle, c[0].angle2, c[0].borders, c[0].evolving) == want
    assert len(read(decks.angles(), tmp_path, contact_edges=False).contacts) == 1


def test_reader_refuses_and_warns(tmp_path):
    with pytest.raises(NotImplementedError, match='PICKED EDGES'):
        read(decks.angles([decks.EDGE, ' , PICKED EDGES']), tmp_path)
    m = read(decks.beams([decks.EDGE, 'R_A, 20.']), tmp_path)
    text = str(m.abaqus.report)
    assert 'surface R_A alone' in text and 'beams and trusses take part' in text
    ln = m.contacts[1].lines
    assert ln.nl == 8 and np.allclose(ln.size_np, 2.)


def test_audit_finds_the_pairs():
    r"""The audit of the pairs adds up to the energy of the contact: given = - stored - dissipated + created"""
    A = []
    s, _, E = compare.run(decks.tubes().replace(', 0.0015\n', ', 0.0006\n'), True, law=lambda m: A.extend(ContactAudit(c) for c in m.contacts))
    q, c = A[1].summary(), s.model.contacts[1]
    assert sum(q['given']['ee'].values()) == pytest.approx(-c.energy, rel=1e-9)
    assert sum(q['created']['ee'].values()) == pytest.approx(-c.energy + c.eelastic + c.edamp + c.efric, abs=1e-6 * c.edamp)
    assert q['events'] and len(q['events'][0]['main_nodes']) == 2


@pytest.mark.parametrize('compiled', [False, True])
def test_restart(tmp_path, compiled):
    r"""A run continued in the middle of the contact equals the run in one piece bit for bit"""
    from crashproof.explicit.fused_contact import fuse_contacts
    from crashproof.explicit.restart import load_restart, save_restart
    from crashproof.explicit.solver import CrashSolver

    def make():
        m = read(decks.slide([decks.EDGE, ' , 45.']), tmp_path)
        if compiled:
            assert fuse_contacts(m) == 2
        return CrashSolver(m)
    a = make()
    while not a.model.contacts[1].npairs:
        a.step()
    save_restart(a, str(tmp_path / 'r.pt'))
    b = make()
    assert not load_restart(b, str(tmp_path / 'r.pt'))['missing']
    for _ in range(60):
        a.step()
        b.step()
    assert torch.equal(a.u, b.u) and a.model.contacts[1].energy == b.model.contacts[1].energy > 0
    assert math.isfinite(a.model.contacts[1].stable_dt())


def test_exclusion_by_the_gap_of_the_pair():
    r"""A thick part hides the contact of two thin walls of the same mesh 4 apart; with ``exclusion='pair'`` it is found, torch as compiled"""
    from crashproof.explicit.contact import Type25
    from crashproof.explicit.fused_contact import FusedType25
    X, Q = decks.sheet([(0., 0.), (10., 0.), (10., 4.), (0., 4.), (0., 24.), (0., 44.)], 30., 3)
    thick = np.where(np.arange(len(Q)) < 12, 0.5, 20.)      # the last wall is thick
    n = {}
    for cls in (Type25, FusedType25):
        for how in ('surface', 'pair'):
            c = cls(Surface(Q, thick=thick, kseg=1.), exclusion=how, margin=5.)
            s = Points(X, c)
            s.step()
            i, j = c.passes[0].cand
            q = c.passes[0]
            n[cls, how] = {(int(q.sec[a]), int(b)) for a, b in zip(i, j) if int(q.sec[a]) < 8 and 6 <= int(b) < 9}
    assert not n[Type25, 'surface'] and not n[FusedType25, 'surface']
    assert n[Type25, 'pair'] >= n[FusedType25, 'pair'] and len(n[FusedType25, 'pair']) >= 8


@pytest.mark.parametrize('cls', CLASSES)
def test_stiff_pair_keeps_the_energy(cls):
    r"""Two light chains of edges cross at their nodes, four pairs at one point, or between them, stiffness far above m / dt^2: the limit keeps
    the energy, and without the limit it is lost"""
    err = {}
    for nodes in (True, False):
        for limit in (0.1, 1e6):
            worst = 0.
            for z in np.linspace(0.3, 0.307, 6)[:-1]:       # where in the increment of 0.007 the contact begins decides
                if nodes:
                    E, X = [(0, 1), (1, 2), (3, 4), (4, 5)], [[-1., 0., 0.], [0., 0., 0.], [1., 0., 0.], [0., -1., z], [0., 0., z], [0., 1., z]]
                else:
                    E, X = [(0, 1), (2, 3)], [[-1., 0., 0.], [1., 0., 0.], [0., -1., z], [0., 1., z]]
                n = len(X) // 2
                c = cls(lines=Lines(E, size=0.2, kline=2e7), vis_s=0., stfac_mdt=limit)
                s = Points(X, c, v=[[0, 0, 0]] * n + [[0, 0, -7.]] * n, dt=1e-3)
                for _ in range(60):
                    s.step()
                worst = max(worst, abs(float((s.v ** 2).sum()) / (49. * n) - 1.))
            err[nodes, limit] = worst
    assert err[True, 0.1] < 0.01 and err[False, 0.1] < 0.02 and min(err[True, 1e6], err[False, 1e6]) > 1., err


@pytest.mark.parametrize('cls', CLASSES)
def test_limit_of_borders_and_of_the_others(cls):
    r"""The first number of ``stfac_mdt`` is for two free borders, the second for every other pair; at a node it is shared by the edges there"""
    X = np.array([[0., 0, 0], [2, 0, 0], [2, 0, 2], [0, 0, 2], [1, -1, -.1], [1, 1, -.1], [1, 1, -2.1], [1, -1, -2.1]])
    surf = lambda: Surface([[0, 1, 2, 3], [4, 5, 6, 7]], thick=1., kseg=1e12)
    k = {}
    for name, kw, at in (('borders', {}, 1.), ('fold', dict(lines=Lines([(4, 5)], size=1., kline=1e12), borders=False), None), ('node', {}, 0.)):
        Y = X.copy()
        if name == 'fold':
            kw = dict(kw, lines=Lines([(0, 1), (4, 5)], size=1., kline=1e12))
        if name == 'node':
            Y[4:, 0] = 0.                                    # over the corner of the first plate
        Y[4:, 2] += 0.09
        c = cls(surf(), stfac_mdt=(0.3, 0.1), vis_s=0., **kw)
        s = Points(Y, c, v=[[0, 0, 0]] * 4 + [[0, 0, 100.]] * 4, dt=1e-3)
        for _ in range(3):
            s.step()
            q = c.passes[0].state
            if (q[:, 2] > 0).any():
                break
        k[name] = float(q[:, 2].max()) * 1e-6
    # unit masses: sum of w^2 / m is 1 between the nodes and 3/2 at the corner, where two edges meet
    assert k == pytest.approx(dict(borders=0.3, fold=0.1, node=0.3 / 1.5 / 2), rel=1e-6), k

