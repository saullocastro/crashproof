r"""Sheets with contact on both sides in TYPE25 and TYPE24.

A node between two sheets changes its segment from the sheet below to the sheet above. The side that it remembers belongs to the
sheet below; carried over with the sign of the product of the normals it says that the node is behind the sheet above. The node then had
the penetration gap + distance and a force through that sheet. The first cases follow one node between two fixed plates,
the others stacks of elastic-plastic shells that hit each other. A node that is behind its last segment is still pushed back.
"""
import json
import os
import sys
import warnings

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'tests'))

from crashproof.explicit.agent_output import AgentOutput  # noqa: E402
from crashproof.explicit.contact import Surface, Type7, Type25  # noqa: E402
from crashproof.explicit.contact_extra import Type24  # noqa: E402
from crashproof.explicit.fused_contact import fuse_contacts  # noqa: E402
from crashproof.explicit.fused_shell import fuse_model  # noqa: E402
from crashproof.explicit.model import CrashModel, Prescribed  # noqa: E402
from crashproof.explicit.plane_stress import J2JohnsonCookPlaneStress, JohnsonCookHardening  # noqa: E402
from crashproof.explicit.shell4 import ShellQEPH  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402
from test_fused_contact import Masses  # noqa: E402

SQUARE = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], float)


def between(z, v, flip=False, law=True, fused=True, M=1.):
    r"""A square of 2 x 2 at the height 0 between fixed plates of 20 x 20 at the heights ``z``, all of thickness 1"""
    up, down = np.array([[4, 5, 6, 7]]), np.array([[7, 6, 5, 4]])
    segs = np.concatenate([[[0, 1, 2, 3]], down if flip else up, [[8, 9, 10, 11]]])
    X = np.concatenate([SQUARE * 10 + [0, 0, z[0]], SQUARE * 10 + [0, 0, z[1]], SQUARE + [0.3, 0.2, 0]])
    v0 = np.zeros_like(X)
    v0[8:, 2] = v
    ct = Type25(Surface(segs, thick=1., kseg=100.), vis_s=0., penetration_jump=law)
    m = CrashModel(X0=X, blocks=[Masses(M * 1e-6 * np.ones(12), 2e-6)], contacts=[ct], v0=v0, prescribed=[Prescribed(np.arange(8), (0, 1, 2))], T=1.)
    if fused:
        assert fuse_contacts(m) == 1
    return CrashSolver(m), ct


@pytest.mark.parametrize('law', [True, 'shift'], ids=['stiffness', 'shift'])
@pytest.mark.parametrize('flip', [False, True])
@pytest.mark.parametrize('fused', [False, True])
def test_node_between_two_plates(flip, fused, law):
    r"""The square moves to and fro between two plates that are 1.96 apart, less than twice the gap

    Its nodes always touch one of the plates, or both. The penetration stays below 1.1 times the largest one that the energy allows, and the
    kinetic energy never exceeds that at the start by more than 3 %; both normals of the upper plate."""
    v, k, m = 200., 50., 1e-6
    s, ct = between((-0.98, 0.98), v, flip, law, fused)
    p, i = ct.passes[0], 8
    deep, ke, seen = 0., 0., set()
    for _ in range(300):
        s.step()
        deep = max(deep, float(p.pold[i:].max()))
        ke = max(ke, float((s.v[8:, 2] ** 2).max()) / v ** 2)
        seen |= set(p.hseg[i:].tolist())
    assert {0, 1} <= seen                                       # both plates had it
    assert deep < 1.1 * (0.02 + v * (m / k) ** 0.5) and ke < 1.03, (deep, ke)


@pytest.mark.parametrize('fused', [False, True])
def test_node_behind_its_last_sheet_is_pushed_back(fused):
    r"""A fast square passes the mid-surface of a plate; a second mesh in the same plane, without a common node, takes it back

    The change to the other mesh happens while the square is behind the plane."""
    X = np.concatenate([(SQUARE + [-1, 0, 0]) * 10, (SQUARE + [1, 0, 0]) * 10, SQUARE + [-1.2, 0, 1.02]])
    v0 = np.zeros_like(X)
    v0[8:] = [100., 0, -1100.]                                 # needs 0.9 ms to 1.3 ms in the plate to stop, and slides over the seam
    ct = Type25(Surface(np.arange(12).reshape(3, 4), thick=1., kseg=1.), vis_s=0.)
    m = CrashModel(X0=X, blocks=[Masses(1e-6 * np.ones(12), 5e-6)], contacts=[ct], v0=v0, prescribed=[Prescribed(np.arange(8), (0, 1, 2))], T=1.)
    if fused:
        assert fuse_contacts(m) == 1
    s, low, change = CrashSolver(m), 1., False
    p = ct.passes[0]
    for _ in range(1500):
        h = p.hseg[8:].clone()
        s.step()
        z = (s.X0 + s.u)[8:, 2]
        low = min(low, float(z.min()))
        change |= bool(((h == 0) & (p.hseg[8:] == 1) & (z < 0)).any())
    assert low < -0.5 and change
    assert float(s.v[8:, 2].min()) > 1095.


# ------------------------------------------------------------------------------------------------
def pile(n, V=8., jitter=0., fused=True, nx=6, ny=4, cls=Type25, nodal=True, factor=.9, **kw):
    r"""``n`` sheets of ``nx x ny`` steel shells of 5 mm, 1.6 mm thick and 0.1 mm apart, that meet with ``V`` between the first and the last (mm, ms, kg)"""
    t, h = 1.6, 5.
    g = np.stack(np.meshgrid(np.arange(nx + 1) * h, np.arange(ny + 1) * h, indexing='ij'), -1).reshape(-1, 2)
    i = (np.arange(nx)[:, None] * (ny + 1) + np.arange(ny)[None]).ravel()
    c = np.stack([i, i + ny + 1, i + ny + 2, i + 1], 1)
    X = np.concatenate([np.c_[g, np.full(len(g), s * (t + 0.1))] for s in range(n)])
    X[:, :2] += jitter * np.random.default_rng(1).uniform(-1, 1, (len(X), 2))
    C = np.concatenate([c + s * len(g) for s in range(n)])
    v0 = np.zeros_like(X)
    v0[:, 2] = np.repeat(np.linspace(V / 2, -V / 2, n), len(g))
    mat = J2JohnsonCookPlaneStress(210., .3, 7.85e-6, JohnsonCookHardening(.3, .5, .5))
    ct = cls(Surface(C, thick=t, kseg=210. * t), **kw)
    m = CrashModel(X0=X, rot=np.ones(len(X), bool), blocks=[ShellQEPH(C, t, mat)], contacts=[ct], v0=v0, T=.3, dt_factor=factor, dt_nodal='interface' if nodal else None)
    if fused:
        fuse_model(m)
        assert fuse_contacts(m) == 1
    return CrashSolver(m), ct


def energies(s, ct, T, E0=None):
    r"""Largest kinetic and smallest contact energy up to ``T``, over the kinetic energy at the start"""
    E0 = float(0.5 * (s.mass[:, None] * s.v ** 2).sum())
    k, c = 0., 0.
    while s.t < T and k < 5.:
        s.step()
        k, c = max(k, s.E['ALLKE'] / E0), min(c, ct.energy / E0)
    return k, c


@pytest.mark.parametrize('cls', [Type25, Type24])
@pytest.mark.parametrize('n,jitter', [(3, 0.), (3, 0.8), (4, 0.8)])
def test_stack_gets_no_energy_from_the_contact(n, jitter, cls):
    r"""Kinetic energy and contact work of three and four sheets stay bounded (before the repair: kinetic energy above 5, contact energy below -10)"""
    k, c = energies(*pile(n, jitter=jitter, cls=cls), T=.3)
    assert k < 1.15 and c > -0.15, (k, c)


def test_compiled_equals_torch():
    r"""The compiled contact follows the torch contact through the changes of the side"""
    (s, a), (t, b) = (pile(3, jitter=.8, fused=f, nx=3, ny=2) for f in (False, True))
    hops = 0
    for _ in range(110):
        h = a.passes[0].hseg.clone()
        s.step()
        t.step()
        j = a.passes[0].hseg
        hops += int(((h >= 0) & (j >= 0) & (h // 6 != j // 6)).sum())
        assert torch.equal(j, b.passes[0].hseg) and torch.equal(a.passes[0].side, b.passes[0].side)
    assert hops > 0 and float((s.u - t.u).abs().max()) < 1e-10 and abs(a.energy - b.energy) < 1e-10


def _output(s, folder, **kw):
    r"""Run with a history row in every fourth increment; the warnings about the work of a contact and the events of the run folder"""
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        AgentOutput(s, str(folder), hist_every=4, arrays=False, **kw).run()
    ev = [json.loads(q) for q in open(os.path.join(str(folder), 'events.jsonl'))]
    return [str(w.message) for w in rec if 'has given' in str(w.message)], [q for q in ev if q['type'] == 'contact_energy']


def test_output_names_a_contact_that_gives_out_energy(tmp_path):
    r"""Four sheets in line with the increment of the elements, too long for this contact: one warning with name, time and size

    With half the increment, and with a limit of 0, there is none."""
    s, ct = pile(4, nodal=False)
    s.model.T = .1
    ct.name = 'sheets'
    text, ev = _output(s, tmp_path / 'a')
    assert len(text) == 1 and len(ev) == 1 and 'contact sheets (number 0)' in text[0] and 't = %.6g' % ev[0]['time'] in text[0]
    q = ev[0]['data']
    assert q['contact'] == 'sheets' and q['share'] < -0.05 and q['energy'] < 0 and ev[0]['level'] == 'warning'
    for name, factor, kw in (('b', .45, {}), ('c', .9, dict(contact_work_limit=0))):
        s, ct = pile(4, jitter=0. if kw else .8, nodal=False, factor=factor)
        s.model.T = .1
        assert _output(s, tmp_path / name, **kw) == ([], [])


def test_energy_stored_at_the_start_may_come_back(tmp_path):
    r"""A plate that starts inside the gap of a TYPE7 is pushed out: the contact gives what it held at the start, no warning about its work

    The kinetic energy of the plate is that energy, `k_0 g^2 (r - 1 - \\ln r)` for each node with `r = 1 - p/g`, less the damping."""
    X = np.concatenate([SQUARE * 10, SQUARE + [0, 0, .7]])
    ct = Type7(np.arange(4, 8), Surface(np.arange(4)[None], thick=1., kseg=100.), gap_min=1., vis_s=0.)
    m = CrashModel(X0=X, blocks=[Masses(1e-6 * np.ones(8), 5e-6)], contacts=[ct], prescribed=[Prescribed(np.arange(4), (0, 1, 2))], T=2e-3)
    with pytest.warns(UserWarning, match='penetrate at the start'):
        s = CrashSolver(m)
    assert _output(s, tmp_path) == ([], [])
    assert abs(ct.energy_start / (4 * 50. * (.7 - 1 - np.log(.7))) - 1) < 1e-12
    assert abs(s.E['ALLKE'] / ct.energy_start - 1) < 0.02 and ct.energy < -0.98 * ct.energy_start


@pytest.mark.parametrize('device_time', [False, True])
def test_energies_of_the_contacts_come_with_the_others(device_time):
    r"""``solver.contact_energies`` is the energy of each contact at the look at the energies, and its sum is ``ALLCT``"""
    s, _ = pile(3, jitter=.8, nx=3, ny=2)
    m = s.model
    c = m.contacts[0]
    segs = c.surf1.segs.cpu().numpy() if torch.is_tensor(c.surf1.segs) else c.surf1.segs
    one, two, three = segs[:6], segs[6:12], segs[12:]
    cts = [Type25(Surface(a, thick=1.6, kseg=336.), Surface(b, thick=1.6, kseg=336.), name=n) for a, b, n in ((one, two, 'low'), (two, three, 'high'))]
    m = CrashModel(X0=m.X0, rot=m.rot, blocks=[ShellQEPH(segs, 1.6, J2JohnsonCookPlaneStress(210., .3, 7.85e-6, JohnsonCookHardening(.3, .5, .5)))],
                   contacts=cts, v0=m.v0 * np.where(m.v0 > 0, 1., .5), T=.3)
    fuse_model(m)
    assert fuse_contacts(m) == 2
    s = CrashSolver(m, device_time=device_time)
    for _ in range(60):
        s.step()
    x = s.contact_energies
    assert x == [q.energy for q in cts] and x[0] != x[1] and x[0] > 0
    assert abs(sum(x) - s.E['ALLCT']) <= 1e-15 * abs(x[0])


def test_balance_of_two_sheets_is_off_by_the_energy_of_the_vibration():
    r"""The balance of two sheets in line is wrong by up to a third, and the whole difference is `\tfrac18 \sum m \Delta t^2 a^2`

    The work of the trapezoid rule changes the kinetic energy at full increments by this term too; it is large while the mesh vibrates near its highest
    frequency. Without it the total stays within 0.3 %."""
    s, ct = pile(2)
    e0 = float(0.5 * (s.mass[:, None] * s.v ** 2).sum())
    raw = net = extra = last = 0.
    while s.t < .3:
        s.step()
        q = float((s.mass[:, None] * s.a ** 2).sum() + (s.Ir[:, None] * s.wdot ** 2).sum()) / 8
        extra, last = extra + s.dt_prev ** 2 * (q - last), q
        e = (s.E['ALLKE'] + s.E['ALLIE'] + s.E['ALLCT']) / e0
        raw, net = max(raw, abs(e - 1)), max(net, abs(e - extra / e0 - 1))
    assert raw > 0.1 and net < 3e-3, (raw, net)
