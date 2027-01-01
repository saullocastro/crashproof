r"""Contact points of border nodes inside the shell (``Type25(border='inside')``) and their capacity shared with the borders, against Abaqus/Explicit 2021"""
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'verif', 'crash', 'contact_border'))
import borders  # noqa: E402
import overlap  # noqa: E402

from crashproof.explicit.border_points import BorderPoints, border_weights, pull_back  # noqa: E402


def _grid(n, a=10.):
    x = np.linspace(0., a * n, n + 1)
    X = np.array([(p, q, 0.) for q in x for p in x])
    Q = np.array([[j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i] for j in range(n) for i in range(n)])
    return torch.as_tensor(X), torch.as_tensor(Q)


def _points(X, Q, h):
    host, w, _ = border_weights(X, Q, torch.full((len(X),), h, dtype=torch.float64), torch.arange(len(X)))
    return host, w, (w[:, :, None] * X[host]).sum(1)


def test_weights_of_a_corner():
    r"""Facet of 10 mm, half thickness 0.5: the point of the corner is t/2 inside both borders; Abaqus shows 0.903, 0.047, 0.047, 0.002"""
    X, Q = _grid(1)
    host, w, P = _points(X, Q, .5)
    assert sorted(w[0].tolist(), reverse=True) == pytest.approx([.9025, .0475, .0475, .0025], abs=1e-12)
    assert P[:, :2].numpy() == pytest.approx(np.clip(X[:, :2].numpy(), .5, 9.5), abs=1e-12)


def test_only_borders_move():
    r"""Border nodes t/2 inwards, inner nodes stay; half of the facet is the most"""
    X, Q = _grid(3)
    P = _points(X, Q, .5)[2]
    assert P[:, :2].numpy() == pytest.approx(np.clip(X[:, :2].numpy(), .5, 29.5), abs=1e-12)
    P = _points(X, Q, 8.)[2]
    assert P[:, :2].numpy() == pytest.approx(np.clip(X[:, :2].numpy(), 5., 25.), abs=1e-12)


def _speeds(h):
    return {n: (float(h[n][2][-1]), float(h[n + 'T'][2][-1])) for n in overlap.SHIFTS}


def test_overlapping_plates_against_abaqus():
    r"""Border nodes on faces together with border against border: speeds after the contact, without damping. Plates that overlap by less than t/2 (LAST) pass each other"""
    h, s = overlap.run()
    v = _speeds(h)
    for n, a in overlap.OBSERVED.items():
        assert sum(v[n]) == pytest.approx(-5000., abs=1e-3), n                       # momentum
        assert v[n][0] == pytest.approx(a[0], abs=200. if n == 'FULL' else 130.), n
    assert v['LAST'][0] == pytest.approx(-5000., abs=1e-6)
    r = s.model.contacts[0]
    assert r.border == 'inside' and s.model.contacts[1].partner == r.name


def test_shared_capacity_is_nearer_to_abaqus():
    r"""Without the partner the borders add their stiffness to that of the nodes beside them: the plates leave each other too fast"""
    def alone(m):
        m.contacts[1].partner = None
    a, b = _speeds(overlap.run()[0]), _speeds(overlap.run(law=alone)[0])
    for n in ('HALF', 'RIM', 'CORNER', 'CROSS'):
        assert abs(a[n][0] - overlap.OBSERVED[n][0]) < 2. / 3. * abs(b[n][0] - overlap.OBSERVED[n][0]), n


def test_compiled_equals_torch_and_restart(tmp_path):
    r"""Displacements to round-off; a restart in the middle of the contact goes on with the same numbers"""
    (_, a), (_, b) = overlap.run(compiled=False), overlap.run(compiled=True)
    assert float((a.u - b.u).abs().max()) < 1e-13 * float(a.u.abs().max())
    from crashproof.explicit.from_abaqus import model_from_abaqus
    from crashproof.explicit.fused_contact import fuse_contacts
    from crashproof.explicit.fused_shell import fuse_model
    from crashproof.explicit.restart import load_restart, save_restart
    from crashproof.explicit.solver import CrashSolver
    p = tmp_path / 'a.inp'
    p.write_text(overlap.deck()[0])

    def new():
        m = model_from_abaqus(str(p))
        fuse_model(m)
        fuse_contacts(m)
        return CrashSolver(m)
    s = new()
    for _ in range(7):                                                               # 12.6 us: all pairs touch
        s.step()
    assert s.model.contacts[0].npairs > 0
    save_restart(s, str(tmp_path / 's.rst'))
    c = new()
    load_restart(c, str(tmp_path / 's.rst'))
    for _ in range(12):
        s.step()
        c.step()
    assert torch.equal(s.u, c.u) and torch.equal(s.v, c.v)


def test_partner_needs_the_law_of_the_increment():
    from crashproof.explicit.edge_contact import EdgeContact
    with pytest.raises(ValueError, match='partner'):
        EdgeContact(surface=object(), partner='a')


def test_border_against_border_against_abaqus():
    r"""Leaning borders, corners over a border and corners over corners: the touch, its place and the speed after it are those of Abaqus/Explicit 2021"""
    text, s = borders.edges()
    h, c = borders.crash(text, s, dt=borders.INCREMENT)
    for n, (speed, height, place) in borders.OBSERVED.items():
        q = borders.touch(h, s, n)
        v = float(h[n + '_B']['V3'][:, -1].mean())
        if height is None:
            assert q is None and v == pytest.approx(-5000., abs=1e-6), n
            continue
        assert q[0] == pytest.approx(height, abs=.01) and q[3][:2] == pytest.approx(place, abs=.03), n
        assert v == pytest.approx(speed, abs=150. if n == 'X' else 75.), n
    P = (c.mass[:, None] * c.v).sum(0)
    assert float(P[2]) == pytest.approx(-5000. * sum(borders.lumped(*s.parts[n][1:], [1.] * len(s.parts[n][2])).sum() for n in s.parts if n[-1] == 'B'), rel=1e-10)
    start = .5 * float(-P[2]) * 5000.
    assert all(float(k.energy) > -1e-3 * start for k in c.model.contacts)              # no contact gives out energy


def test_sheets_that_slide_off_a_border():
    r"""The contact goes over from the facet to the bar inside its border: displacement and speed of Abaqus/Explicit 2021, and the energy stays"""
    text, s = borders.off()
    h, c = borders.crash(text, s)
    for n, u, v in (('FLAT', .671, 587.), ('SKEW', .648, 568.), ('UP', -.218, -12.)):
        w = borders.lumped(*s.parts[n][1:], np.ones(len(s.parts[n][2])))
        assert w @ h[n]['U3'][:, -1] / w.sum() == pytest.approx(u, abs=.015) and w @ h[n]['V3'][:, -1] / w.sum() == pytest.approx(v, abs=15.), n
    start = c.E['ALLKE'] + c.E['ALLIE'] + c.E['ALLCT']
    r = c.model.contacts[0]
    assert r.energy > 0. and r.energy == pytest.approx(r.efric + r.edamp + r.eelastic, abs=2e-4 * start)


def test_borders_compiled_equal_torch():
    text, s = borders.edges()

    def short(m):
        m.T = 1.2e-5
    a, b = (borders.crash(text, s, 1., short, q)[1] for q in (False, True))
    assert any(float(q.energy) != 0. for q in a.model.contacts)
    assert float((a.u - b.u).abs().max()) < 1e-13 * float(a.u.abs().max())


def test_points_keep_force_moment_and_power():
    X, Q = _grid(3)
    X = X + .3 * torch.rand(X.shape, dtype=X.dtype, generator=torch.Generator().manual_seed(1))
    p = BorderPoints(X, Q, torch.full((len(X),), .5, dtype=torch.float64), torch.arange(len(X)))
    n = torch.tensor([0, 1, 5, 15])
    F, v = (torch.rand(q, 3, dtype=torch.float64, generator=torch.Generator().manual_seed(q)) for q in (4, len(X)))
    nd, f = p.spread(F, n)
    x = p.values(X, n)
    assert torch.allclose(f.sum(0), F.sum(0), atol=1e-14)
    assert torch.allclose(torch.linalg.cross(X[nd], f).sum(0), torch.linalg.cross(x, F).sum(0), atol=1e-12)
    assert float((v[nd] * f).sum()) == pytest.approx(float((p.values(v, n) * F).sum()), rel=1e-13)
    assert torch.equal(p.values(X)[n], x)
    alive = torch.ones(len(Q), dtype=torch.bool)
    assert not p.leave(alive)
    alive[0] = False
    assert p.leave(alive) and torch.equal(p.values(X, n)[0], X[0])                      # its facet is gone: back to the node


def test_facet_ends_inside_its_free_borders():
    X, Q = _grid(1)
    xs, z = X[Q], torch.tensor([[0., 0., 1.]], dtype=torch.float64)
    free, h = torch.tensor([[True, True, False, False]]), torch.tensor([.5], dtype=torch.float64)
    P, moved = pull_back(xs, z, torch.tensor([False]), free, h, torch.tensor([[10., 0., 0.]], dtype=torch.float64))
    assert P[0].tolist() == pytest.approx([9.5, .5, 0.]) and bool(moved)
    P, moved = pull_back(xs, z, torch.tensor([False]), free, h, torch.tensor([[0., 10., 0.]], dtype=torch.float64))
    assert P[0].tolist() == [0., 10., 0.] and not bool(moved)


def test_three_borders_at_a_node():
    r"""A web on the border of a skin: the contact point moves by t/2 into the skin; two sheets that meet in a point keep it at the node"""
    X = torch.tensor([(-10., 0, 0), (0, 0, 0), (10, 0, 0), (-10, 10, 0), (0, 10, 0), (10, 10, 0), (0, 0, 10), (0, 10, 10)], dtype=torch.float64)
    P = _points(X, torch.tensor([(0, 1, 4, 3), (1, 2, 5, 4), (1, 4, 7, 6)]), .5)[2]
    assert P[1].tolist() == pytest.approx([0., .5, 0.])
    X = torch.tensor([(0., 0, 0), (10, 0, 0), (10, 10, 0), (0, 10, 0), (-10, 0, 0), (-10, -10, 0), (0, -10, 0)], dtype=torch.float64)
    assert _points(X, torch.tensor([(0, 1, 2, 3), (0, 4, 5, 6)]), .5)[2][0].tolist() == [0., 0., 0.]


def test_contact_thickness_of_facets():
    r"""0.6 times the largest height of the triangles at the corners; radii observed in Abaqus/Explicit 2021 (probe.py: cap15, small2, quada, trap)"""
    from crashproof.explicit.from_abaqus import _general_contact_thickness as cap
    X = np.array([(0, 0, 0), (10, 0, 0), (10 * np.cos(np.pi / 12), 10 * np.sin(np.pi / 12), 0), (2, 0, 0), (2, 2, 0), (0, 2, 0), (12, 3, 0), (2.9, 3, 0), (4, 0, 0), (4, 1, 0), (0, 3, 0)], float)
    th = cap(np.array([(0, 1, 2, 2), (0, 3, 4, 5), (0, 1, 6, 7), (0, 8, 9, 10)]), np.array([3., 3., 3., 4.]), X)[0]
    assert .5 * th == pytest.approx([.7765, .4243, .9, .805], abs=1e-3)


def test_node_between_two_thicknesses_takes_the_smaller_one():
    from crashproof.explicit.contact import Surface, Type25
    X, Q = _grid(2)
    s = Surface(Q.numpy(), thick=np.array([1., 2., 1., 2.]), kseg=np.ones(4), name='s')
    s.setup(X)
    a, b = (Type25(s, None, istf=8, penetration_jump='shift', node_thickness=q)._node_gap(s) for q in ('max', 'min'))
    assert a[1].item() == 1. and b[1].item() == .5 and a[0] == b[0] == .5 and a[2] == b[2] == 1.
