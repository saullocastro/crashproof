r"""Contact time step with rigid bodies whose nodes carry no mass (:func:`crashproof.explicit.rigid.contact_masses`)

A rigid plate with all its mass on the master node (Abaqus ``*RIGID BODY`` + ``*MASS`` on the
reference node, OpenRadioss ``/RBODY`` with massless secondary nodes or the mass on the card)
falls onto a block of solids:

- the contact masses: a share of the body's mass at the massless rigid nodes, the effective mass
  with the rotation when it is free; the nodal masses elsewhere (same tensor without rigid
  bodies);
- with Type7 and Type25 the contact time step stays finite (before: ``2 sqrt(0 / k)``), the
  impact conserves momentum and energy to the usual contact level;
- the compiled TYPE25 takes the same masses (equal to the torch interface);
- an Abaqus deck with the mass on the reference node runs through the impact.
"""
import os
import warnings

import numpy as np
import pytest
import torch

from crashproof.explicit.contact import Surface, Type7, Type25
from crashproof.explicit.hex8r import ElasticSolid, Hex8R
from crashproof.explicit.model import CrashModel, Prescribed
from crashproof.explicit.rigid import RigidBody, contact_masses
from crashproof.explicit.solver import CrashSolver


@pytest.fixture(autouse=True)
def _f64():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def _model(kind='type25', mass_on='node', fix_rot=True, M=2e-5, v=-5000.):
    r"""Elastic block 4 x 4 x 2 mm (Hex8R, 2 x 2 x 1), bottom fixed; rigid plate 6 x 6 mm
    (2 x 2 quads) 0.05 mm above it, mass ``M`` on the master (``'node'``: added nodal mass,
    ``'card'``: RigidBody(mass=M)); plate velocity ``v``"""
    n = 2
    xs = np.linspace(0., 4., n + 1)
    idx = lambda i, j, k: (k * (n + 1) + j) * (n + 1) + i
    X = [[x, y, z] for z in (0., 2.) for y in xs for x in xs]
    conn = [[idx(i, j, 0), idx(i + 1, j, 0), idx(i + 1, j + 1, 0), idx(i, j + 1, 0),
             idx(i, j, 1), idx(i + 1, j, 1), idx(i + 1, j + 1, 1), idx(i, j + 1, 1)]
            for j in range(n) for i in range(n)]
    nb = len(X)
    ps = np.linspace(-1., 5., 3)
    X += [[x, y, 2.05] for y in ps for x in ps]
    plate = np.arange(nb, nb + 9)
    q = [[0, 1, 4, 3], [1, 2, 5, 4], [3, 4, 7, 6], [4, 5, 8, 7]]
    psegs = plate[np.array(q)][:, [0, 3, 2, 1]]          # normals down
    master = len(X)
    X.append([2., 2., 2.05])
    X = np.array(X)
    nn = len(X)
    mat = ElasticSolid(210000., 0.3, 7.85e-9)
    blk = Hex8R(np.array(conn), mat, hourglass='physical')
    top = [idx(i, j, 1) for j in range(n + 1) for i in range(n + 1)]
    tsegs = np.array([[idx(i, j, 1), idx(i + 1, j, 1), idx(i + 1, j + 1, 1), idx(i, j + 1, 1)]
                      for j in range(n) for i in range(n)])
    K = 210000. / (3 * (1 - 0.6))
    kt = K * 4. / 4.                                   # K S^2 / V of the block faces (S = 4, V = 4)
    added = np.zeros(nn)
    if mass_on == 'node':
        added[master] = M
    J = (1e-5, 1e-5, 2e-5, 0., 0., 0.)
    rb = RigidBody(master, plate, mass=M if mass_on == 'card' else 0., J=J, ispher=3, icog=3)
    rot = np.zeros(nn, bool)
    rot[master] = True
    bot = [idx(i, j, 0) for j in range(n + 1) for i in range(n + 1)]
    pres = [Prescribed(np.array(bot), (0, 1, 2), 'fixed'),
            Prescribed(np.array([master]), (0, 1) + ((3, 4, 5) if fix_rot else ()), 'fixed')]
    if kind == 'type25':
        ct = Type25(Surface(tsegs, kseg=kt), Surface(psegs, kseg=kt))
    else:
        ct = Type7(np.array(top), Surface(psegs, kseg=kt), ks=kt, gap_min=0.01)
    v0 = np.zeros((nn, 3))
    v0[master, 2] = v
    v0[plate, 2] = v
    m = CrashModel(X0=X, rot=rot, blocks=[blk], rigid=[rb], contacts=[ct], prescribed=pres,
                   added_mass=added, v0=v0, T=1.)
    return m, rb, ct


def test_contact_masses_values():
    r"""Contact masses at the massless nodes of a rigid body against `min(M/n, 1/(1/M + d^2/J_min))`.

    The rotational term is absent when the rotations are fixed. The tolerance is 1e-12, or the
    default of ``torch.allclose`` for the share `M/n`. Other nodes keep exactly their nodal mass,
    and without rigid bodies the nodal mass tensor itself is returned."""
    for fix_rot in (True, False):
        for mass_on in ('node', 'card'):
            m, rb, ct = _model(mass_on=mass_on, fix_rot=fix_rot)
            s = CrashSolver(m)
            mc = contact_masses(s)
            M = rb.M
            assert M == pytest.approx(2e-5, rel=1e-12)
            sl = torch.as_tensor(rb.slaves)
            share = M / 10.
            if fix_rot:
                assert torch.allclose(mc[sl], torch.full((9,), share))
            else:
                d2 = ((s.X0[sl] + s.u[sl] - s.X0[rb.master]) ** 2).sum(1)
                ref = torch.minimum(torch.full((9,), share), 1. / (1. / M + d2 / float(rb.Jp.min())))
                assert torch.allclose(mc[sl], ref, rtol=1e-12)
                assert float(mc[sl].min()) < share          # far corners: rotation governs
            # other nodes: the nodal masses
            other = torch.ones(s.nn, dtype=torch.bool)
            other[sl] = False
            other[rb.master] = mass_on == 'node'
            assert torch.equal(mc[other], s.mass[other])
    # no rigid body: the nodal masses themselves
    m, rb, ct = _model()
    m.rigid = []
    m.v0[:] = 0.
    s = CrashSolver(m)
    assert contact_masses(s) is s.mass


@pytest.mark.parametrize('kind', ['type25', 'type7'])
@pytest.mark.parametrize('mass_on', ['node', 'card'])
def test_impact_with_massless_rigid_nodes(kind, mass_on):
    r"""A rigid plate with all its mass on the master hits an elastic block: the
    time step stays finite.

    With Type25 and Type7 the increment stays above 0.3 of the initial one and the plate loses at
    least 10 % of its velocity. ALLKE + ALLIE + ALLCT stays within 5e-3 of the initial kinetic
    energy (2.3e-3 with Type7, 8e-5 with Type25; second order in the increment)."""
    m, rb, ct = _model(kind, mass_on)
    s = CrashSolver(m)
    dt0 = s.dt
    dts, pmax = [], 0.
    while s.t < 3e-5:
        s.step()
        dts.append(s.dt)
        pmax = max(pmax, ct.npairs)
    assert pmax > 0                                      # contact took place
    assert min(dts) > 0.3 * dt0                          # no collapse of the time step
    assert ct.stable_dt() > 0.
    # the plate is stopped and pushed back; energy balance of the run
    E = s.E
    assert float(s.v[rb.master, 2]) > -5000. * 0.9
    tot = E['ALLKE'] + E['ALLIE'] + E['ALLCT']
    ke0 = 0.5 * rb.M * 5000. ** 2
    assert tot == pytest.approx(ke0, rel=5e-3)


def test_fused_type25_same_contact_masses():
    r"""Compiled TYPE25 against the torch interface with massless rigid nodes, over 300 increments.

    Contact takes place with the same largest number of pairs. The displacements agree to 1e-12 of the
    largest one, and the contact time step to 1e-12 (round-off)."""
    fc = pytest.importorskip('crashproof.explicit.fused_contact')
    m1, rb1, c1 = _model('type25', 'node')
    m2, rb2, c2 = _model('type25', 'node')
    c2.__class__ = fc.FusedType25
    s1, s2 = CrashSolver(m1), CrashSolver(m2)
    pmax = [0, 0]
    for _ in range(300):
        s1.step()
        s2.step()
        pmax = [max(p, int(c.npairs)) for p, c in zip(pmax, (c1, c2))]
    assert pmax[0] == pmax[1] > 0                        # both had the same contact
    assert torch.allclose(s1.u, s2.u, rtol=0, atol=1e-12 * float(s1.u.abs().max()))
    assert c2.stable_dt() == pytest.approx(c1.stable_dt(), rel=1e-12)


def test_abaqus_rigid_cap_mass_on_reference_node(tmp_path):
    r"""An Abaqus rigid cap with its mass on the reference node runs 40
    increments through the impact.

    The other nodes of the cap have no mass. The increment stays above 0.3 of the initial one from
    the first contact on."""
    from crashproof.explicit.from_abaqus import AbaqusWarning, model_from_abaqus
    import test_abaqus_reader as tar
    p = os.path.join(str(tmp_path), 'd.inp')
    with open(p, 'w') as f:      # faster impactor: contact after about 1e-5
        f.write(tar.RIGID_DECK.replace('RP, 3, -1000.', 'RP, 3, -1.2e5')
                .replace('*Dynamic, Explicit\n, 1e-5', '*Dynamic, Explicit\n, 3e-5').strip('\n') + '\n')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', AbaqusWarning)
        m = model_from_abaqus(p)
    s = CrashSolver(m)
    rb = [r for r in m.rigid if isinstance(r, RigidBody)][0]
    assert float(s.mass[torch.as_tensor(rb.slaves)].max()) == 0.
    dt0 = s.dt
    k = 0
    assert m.T == 3e-5
    while k < 40 and s.t < m.T * (1. - 1e-12):
        s.step()
        if m.contacts[0].npairs > 0 or k:
            k += 1
            assert s.dt > 0.3 * dt0, (s.t, s.dt, dt0)
    assert k == 40
