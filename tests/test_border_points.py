r"""Contact points of border nodes inside the shell (``Type25(border='inside')``) and their capacity shared with the borders, against Abaqus/Explicit 2021"""
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'verif', 'crash', 'contact_border'))
import overlap  # noqa: E402

from crashproof.explicit.border_points import border_weights  # noqa: E402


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
    r"""Border nodes on faces together with border against border: speeds after the contact, without damping. The plates that overlap by less than t/2 (LAST) do not touch in
    Abaqus; here their borders do, which is a known difference"""
    h, s = overlap.run()
    v = _speeds(h)
    for n, a in overlap.OBSERVED.items():
        assert sum(v[n]) == pytest.approx(-5000., abs=1e-3), n                       # momentum
        if n != 'LAST':
            assert v[n][0] == pytest.approx(a[0], abs=200. if n == 'FULL' else 130.), n
    assert v['LAST'][1] < -1000.
    r = s.model.contacts[0]
    assert r.border == 'inside' and s.model.contacts[1].partner == r.name


def test_shared_capacity_is_nearer_to_abaqus():
    r"""Without the partner the borders add their stiffness to that of the nodes beside them: the plates leave each other too fast"""
    def alone(m):
        m.contacts[1].partner = None
    a, b = _speeds(overlap.run()[0]), _speeds(overlap.run(law=alone)[0])
    for n in ('HALF', 'RIM', 'CORNER', 'CROSS'):
        assert abs(a[n][0] - overlap.OBSERVED[n][0]) < abs(b[n][0] - overlap.OBSERVED[n][0]) - 50., n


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
