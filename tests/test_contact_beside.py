r"""One-sided contact of Type25 and Type24 with solid faces: which nodes below the plane of a face are in contact
(:func:`crashproof.explicit.contact.in_front`), torch and compiled, CPU and CUDA.

The nodes start above the faces and are moved to the tested positions; the contact is then evaluated
once (no jump law, no damping), so that the force is ``k p`` with ``k = K / 2``.
"""
import math
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
fc = pytest.importorskip('crashproof.explicit.fused_contact')
from test_fused_contact import Masses  # noqa: E402
from crashproof.explicit.contact import Surface, Type25  # noqa: E402
from crashproof.explicit.contact_extra import Type24  # noqa: E402
from crashproof.explicit.model import CrashModel  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402

K = 1000.
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='no CUDA device')
MODES = [(False, 'cpu'), (True, 'cpu'), ('type24', 'cpu'), pytest.param(False, 'cuda', marks=cuda),
         pytest.param(True, 'cuda', marks=cuda), pytest.param('type24', 'cuda', marks=cuda)]


def _strip(angle, n=2):
    r"""Two strips of ``n`` unit squares sharing the edge x = 0, normals up: the left one flat, the right
    one turned by ``angle`` (degrees, positive: up, a concave edge)"""
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    row = lambda x, z: [[x, y, z] for y in range(n + 1)]
    X = np.array(row(-1., 0.) + row(0., 0.) + row(c, s))
    m = n + 1
    segs = [[k * m + j, (k + 1) * m + j, (k + 1) * m + j + 1, k * m + j + 1] for k in range(2) for j in range(n)]
    return X, np.array(segs)


def _forces(X, segs, pts, fused, device):
    r"""Contact forces on nodes placed at ``pts``, and the solver and contact; ``fused``: ``False`` torch
    Type25, ``True`` compiled, ``'type24'`` torch Type24 (nodes-to-surface)"""
    pts = np.atleast_2d(np.asarray(pts, float))
    away = np.c_[np.zeros(len(pts)), np.zeros(len(pts)), 50. + 3. * np.arange(len(pts))]
    Xa = np.vstack([X, away])
    sec = len(X) + np.arange(len(pts))
    # the secondary nodes belong to degenerate segments of their own (a surface without area)
    ss = np.stack([sec, sec, sec, sec], 1)
    if fused == 'type24':
        ct = Type24(None, Surface(segs, kseg=K), nodes=sec, vis_s=0.)
        ct.penetration_jump = False
        fused = False
    else:
        ct = Type25(Surface(segs, kseg=K), Surface(ss, kseg=K), vis_s=0., penetration_jump=False)
    m = CrashModel(X0=Xa, blocks=[Masses(np.ones(len(Xa)), 1e-3)], contacts=[ct], T=1.)
    if fused:
        assert fc.fuse_contacts(m) == 1
    s = CrashSolver(m, device=device)
    s.u[sec] = torch.as_tensor(pts - away, dtype=s.u.dtype, device=s.dev)
    s.fcont.zero_()
    ct.forces(s, 1e-3)
    return s.fcont[sec].cpu().numpy(), s, ct


@pytest.mark.parametrize('fused,device', MODES)
def test_border_of_a_flat_face(fused, device):
    r"""Nodes below a flat face are in contact, also slightly beside its border.

    Contacting nodes get the closed-form normal force `K p / 2`, `p` the depth below the plane and
    not the distance to the border (1e-9 absolute, on 5); nodes farther outside or above the face
    get exactly zero. On unit segments a node 0.005 outside the border is in contact, one 0.02
    outside is not."""
    X, segs = _strip(0.)
    y, p = 1.3, 0.01
    pts = [[0.4, y, -p], [0., y, -p], [1.005, y, -p], [1.02, y, -p], [1.3, y, -p], [1.3, y, -0.3],
           [0.5, 2.005, -p], [0.5, 2.02, -p], [1.005, 2.005, -p], [1.3, 2.3, -0.2], [0.4, y, p]]
    f, _, _ = _forces(X, segs, pts, fused, device)
    on = np.array([1, 1, 1, 0, 0, 0, 1, 0, 1, 0, 0], bool)
    assert np.allclose(f[on], [0., 0., 0.5 * K * p], atol=1e-9)         # the depth, not the distance to the border
    assert np.array_equal(f[~on], np.zeros((int((~on).sum()), 3)))


@pytest.mark.parametrize('fused,device', MODES)
@pytest.mark.parametrize('angle', [10., 40., 90.])
def test_concave_edge_has_no_hole(angle, fused, device):
    r"""Nodes below the common edge of two faces of a concave surface: in contact on every path"""
    X, segs = _strip(angle)
    r = 0.02
    a = np.radians(np.linspace(-0.5 * angle, 1.5 * angle, 41))
    f, _, _ = _forces(X, segs, np.c_[r * np.sin(a), np.full(41, 0.7), -r * np.cos(a)], fused, device)
    mag = np.linalg.norm(f, axis=1)
    assert (mag > 0.5 * K * r * math.cos(math.radians(0.5 * angle + 1.))).all() and (mag < 0.5 * K * r * (1 + 1e-9)).all()


@pytest.mark.parametrize('fused,device', MODES)
@pytest.mark.parametrize('angle', [-10., -40., -90.])
def test_convex_edge(angle, fused, device):
    r"""Outside a convex edge there is no force, inside there is"""
    X, segs = _strip(angle)
    t = math.radians(-angle)
    # outward side of the second face, beyond the edge and below the plane of the first one
    pts = [[0.3 * math.cos(g), 0.7, -0.3 * math.sin(g)] for g in np.linspace(0.1, 0.95, 9) * t]
    f, _, _ = _forces(X, segs, pts, fused, device)
    assert np.array_equal(f, np.zeros_like(f))
    f, _, _ = _forces(X, segs, [[-0.05 * math.sin(0.5 * t), 0.7, -0.05 * math.cos(0.5 * t)]], fused, device)
    assert np.linalg.norm(f) > 0.


@pytest.mark.parametrize('angle', [-90., -30., 0., 35., 90.])
def test_compiled_equals_torch_random_nodes(angle):
    r"""Compiled Type25 equals the torch Type25 for 400 random nodes around a flat, concave or
    convex edge.

    The strip has quadrilaterals and triangles, and more than 20 nodes are in contact. Forces agree
    to 1e-10 times the segment stiffness `K` (round-off), on the CPU and, if present, on CUDA."""
    X, segs = _strip(angle, n=3)
    segs = np.vstack([segs[:-1], [segs[-1][[0, 1, 2, 2]], segs[-1][[0, 2, 3, 3]]]])      # with triangles
    rng = np.random.default_rng(0)
    pts = np.c_[rng.uniform(-1.2, 1.2, 400), rng.uniform(-0.2, 3.2, 400), rng.uniform(-0.6, 0.6, 400)]
    dev = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])
    ref, _, c0 = _forces(X, segs, pts, False, 'cpu')
    assert (np.abs(ref).sum(1) > 0).sum() > 20
    for d in dev:
        f, _, c = _forces(X, segs, pts, True, d)
        assert np.allclose(f, ref, atol=1e-10 * K, rtol=0)


def test_type24_remembered_face():
    r"""A node deeper than ``l / 2`` keeps its face (Type24) with its depth as the penetration, also past
    the edge shared with the neighbour; beside the border of the surface it is released"""
    X, segs = _strip(0.)
    y, p = 0.4, 0.7
    f, s, ct = _forces(X, segs, [[0.6, y, -0.3]], 'type24', 'cpu')
    n, hist = len(X), []
    X0 = s.X0[n].clone()
    for q in ([0.6, y, -0.3], [0.6, y, -p], [-0.2, y, -p], [-0.2, y, -0.4], [0.6, y, -0.4], [0.6, y, -p],
              [1.005, y, -p], [1.02, y, -p], [0.6, y, -p]):
        s.u[n] = torch.tensor(q, dtype=s.u.dtype) - X0
        s.fcont.zero_()
        ct.forces(s, 1e-3)
        hist.append(float(s.fcont[n, 2]) / (0.5 * K))
        assert float(s.fcont[n, :2].abs().max()) < 1e-9
    # last position: deeper than l/2 without a remembered face, no new contact
    assert np.allclose(hist, [0.3, p, p, 0.4, 0.4, p, p, 0., 0.], atol=1e-12)
