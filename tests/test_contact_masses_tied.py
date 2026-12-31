r"""Contact time step at tied secondary nodes without mass (:func:`crashproof.explicit.rigid.contact_masses`)

A shell skin is tied (:class:`~crashproof.explicit.tied.TiedType2`) to the top face of a block of
solids, so its nodes give their mass to the block nodes and keep none; an elastic impactor block
falls onto the skin. The contact pairs then have a massless secondary side:

- the contact masses give the tied secondary nodes without mass the effective mass of the tie,
  `(\sum_j H_j^2/m_j)^{-1}` over the nodes of their main segment, and keep every other mass;
- with Type7 and Type25 the contact time step stays finite (before: `\Delta t \to 0`, also
  checked) and the tied skin, whose nodes coincide with the block nodes, moves as the same skin
  merged onto the block nodes (same impactor motion, time steps and energies); the compiled
  TYPE25 takes the same masses.
"""
import numpy as np
import pytest
import torch

from crashproof.explicit.contact import Surface, Type7, Type25
from crashproof.explicit.contact_extra import Type24
from crashproof.explicit.hex8r import ElasticSolid, Hex8R
from crashproof.explicit.model import CrashModel, Prescribed
from crashproof.explicit.plane_stress import ElasticPlaneStress
from crashproof.explicit.rigid import contact_masses
from crashproof.explicit.shell4 import Shell4
from crashproof.explicit.solver import CrashSolver
from crashproof.explicit.tied import TiedType2


@pytest.fixture(autouse=True)
def _f64():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def _grid(n, L, z, x0=0.):
    xs = np.linspace(x0, x0 + L, n + 1)
    return [[x, y, z] for y in xs for x in xs]


def tied_model(kind='type25', v=-5000., tie=True):
    r"""Block 4 x 4 x 2 mm (Hex8R 2 x 2 x 1, bottom fixed); a 0.2 mm Shell4 skin (2 x 2) on its
    top face, nodes tied to it; an elastic Hex8R impactor 3 x 3 x 1 mm (1 x 1 x 1) 0.05 mm above
    the skin with velocity ``v``; contact skin/impactor (Type25 or Type7 with the skin nodes as
    secondary nodes)"""
    n = 2
    X = []
    lo = _grid(n, 4., 0.) + _grid(n, 4., 2.)
    X += lo
    g = lambda i, j, k: k * (n + 1) ** 2 + j * (n + 1) + i
    hconn = [[g(i, j, 0), g(i + 1, j, 0), g(i + 1, j + 1, 0), g(i, j + 1, 0),
              g(i, j, 1), g(i + 1, j, 1), g(i + 1, j + 1, 1), g(i, j + 1, 1)] for j in range(n) for i in range(n)]
    top = np.array([[g(i, j, 1), g(i + 1, j, 1), g(i + 1, j + 1, 1), g(i, j + 1, 1)]
                    for j in range(n) for i in range(n)])
    s0 = len(X)
    if tie:
        X += _grid(n, 4., 2.)    # skin nodes, coincident with the block top
        sk = lambda i, j: s0 + j * (n + 1) + i
    else:                        # (reference) the skin on the block nodes, no tie
        sk = lambda i, j: g(i, j, 1)
    sconn = np.array([[sk(i, j), sk(i + 1, j), sk(i + 1, j + 1), sk(i, j + 1)] for j in range(n) for i in range(n)])
    skin = np.unique(sconn)
    i0 = len(X)
    X += _grid(1, 3., 2.05, 0.5) + _grid(1, 3., 3.05, 0.5)
    imp = np.arange(i0, i0 + 8)
    iconn = np.array([[i0, i0 + 1, i0 + 3, i0 + 2, i0 + 4, i0 + 5, i0 + 7, i0 + 6]])
    ibot = np.array([[i0, i0 + 2, i0 + 3, i0 + 1]])         # normal down
    X = np.array(X, float)
    nn = len(X)
    steel = ElasticSolid(210000., 0.3, 7.85e-9)
    blk = Hex8R(np.array(hconn), steel, hourglass='physical')
    shl = Shell4(sconn, 0.2, ElasticPlaneStress(70000., 0.3, 2.7e-9), N=3)
    ib = Hex8R(iconn, steel, hourglass='physical')
    tie = TiedType2(skin, top) if tie else None
    K = 210000. / (3 * (1 - 0.6))
    kt = K * 4. / 2.
    if kind == 'type25':
        ct = Type25(Surface(sconn, kseg=kt), Surface(ibot, kseg=kt))
    elif kind == 'type24':
        ct = Type24(Surface(sconn, kseg=kt), Surface(ibot, kseg=kt))
    else:
        ct = Type7(skin, Surface(ibot, kseg=kt), ks=kt, gap_min=0.01)
    rot = np.zeros(nn, bool)
    rot[skin] = True
    bot = np.arange((n + 1) ** 2)
    v0 = np.zeros((nn, 3))
    v0[imp, 2] = v
    m = CrashModel(X0=X, rot=rot, blocks=[blk, shl, ib], rigid=[tie] if tie else [], contacts=[ct],
                   prescribed=[Prescribed(bot, (0, 1, 2), 'fixed')], v0=v0, T=1.)
    return m, tie, ct, imp


def test_tied_contact_masses_values():
    r"""Contact masses of tied nodes without mass against the closed form ``1 / sum_j(H_j^2 /
    m_j)``.

    The sum runs over the nodes of their main segment (tolerance 1e-14, round-off). Every other
    node keeps exactly its nodal mass."""
    m, tie, ct, imp = tied_model()
    s = CrashSolver(m)
    sec = tie.sec
    assert float(s.mass[sec].abs().max()) == 0.          # the tie took the skin masses
    mc = contact_masses(s)
    ref = 1. / ((tie.H ** 2) / s.mass[tie.seg]).sum(1)
    assert torch.allclose(mc[sec], ref, rtol=1e-14, atol=0.)
    assert float(mc[sec].min()) > 0.
    other = torch.ones(s.nn, dtype=torch.bool)
    other[sec] = False
    assert torch.equal(mc[other], s.mass[other])          # every other node keeps its mass


def _impact(kind, tied_masses=True, T=4e-5, tie=True):
    m, t, ct, imp = tied_model(kind, tie=tie)
    s = CrashSolver(m)
    if not tied_masses:                                   # the contact masses before the fix
        s._contact_mass_tied = []
    dt0 = s.dt
    dts, pmax = [], 0
    while s.t < T and len(dts) < 20000:
        try:
            s.step()
        except RuntimeError as e:                         # an increment of zero stops the run and names the contact
            assert not tied_masses and 'time increment is 0' in str(e) and 'contact' in str(e)
            dts.append(0.)
            break
        dts.append(s.dt)
        pmax = max(pmax, ct.npairs)
    return s, ct, imp, dt0, dts, pmax


@pytest.mark.parametrize('kind', ['type25', 'type7', 'type24'])
def test_massless_tied_nodes_collapse_without_the_tied_masses(kind):
    r"""Control: without the contact masses of the tied nodes the time step collapses, below 1e-3 of
    the initial one, in the impact on the massless tied skin (Type25, Type7 and Type24)."""
    s, ct, imp, dt0, dts, pmax = _impact(kind, tied_masses=False, T=4e-5)
    assert pmax > 0
    assert min(dts) < 1e-3 * dt0                          # the time step collapses (open since D194)


@pytest.mark.parametrize('kind', ['type25', 'type7', 'type24'])
def test_impact_on_tied_massless_nodes(kind):
    r"""Impact on a tied massless skin against the same skin merged onto the block nodes.

    The tied nodes coincide with the block nodes, so both models must move alike: time steps to
    1e-12, impactor displacements and ALLIE, ALLCT, ALLHG to 1e-9. The time step stays above 0.3 of
    the initial one and the impactor bounces back."""
    # the skin nodes coincide with the block nodes, so the tied skin must move as the same skin
    # merged onto the block nodes (which carry the masses): same impactor motion and energies
    s, ct, imp, dt0, dts, pmax = _impact(kind)
    r, ctr, impr, dtr0, dtsr, pmr = _impact(kind, tie=False)
    assert pmax > 0 and pmr > 0                           # contact took place
    assert min(dts) > 0.3 * dt0                           # no collapse of the time step
    assert ct.stable_dt() > 0.
    assert dts == pytest.approx(dtsr, rel=1e-12)
    vz = float(s.v[torch.as_tensor(imp), 2].mean())
    assert vz > 0.                                        # the impactor bounced back
    i, ir = torch.as_tensor(imp), torch.as_tensor(impr)   # the impactor nodes of each model
    assert torch.allclose(s.u[i], r.u[ir], rtol=0., atol=1e-9 * float(r.u[ir].abs().max()))
    for q in ('ALLIE', 'ALLCT', 'ALLHG'):
        assert s.E[q] == pytest.approx(r.E[q], rel=1e-9, abs=1e-12)


def test_fused_type25_same_tied_contact_masses():
    r"""Compiled against torch TYPE25 in the impact on the tied skin: displacements after 300
    increments and the contact time step agree to 1e-12, so both use the same tied contact
    masses."""
    fc = pytest.importorskip('crashproof.explicit.fused_contact')
    m1, t1, c1, _ = tied_model()
    m2, t2, c2, _ = tied_model()
    c2.__class__ = fc.FusedType25
    s1, s2 = CrashSolver(m1), CrashSolver(m2)
    pmax = 0
    for _ in range(300):
        s1.step()
        s2.step()
        pmax = max(pmax, c1.npairs)
    assert pmax > 0
    assert torch.allclose(s1.u, s2.u, rtol=0, atol=1e-12 * float(s1.u.abs().max()))
    assert c2.stable_dt() == pytest.approx(c1.stable_dt(), rel=1e-12)


def _energy_ratio(bv_energy, T=2e-5):
    r"""Merged-skin Type25 impact to ``T`` with the bulk viscosity work of the Hex8R blocks
    integrated as ``bv_energy``: (ALLIE + ALLKE + ALLCT) / initial ALLKE, contact energy, the
    work of the impactor's nodal forces (trapezoidal) and its internal energy, displacements"""
    m, t, ct, imp = tied_model('type25', tie=False)
    ib = m.blocks[2]
    for b in (m.blocks[0], ib):
        b.bv_energy = bv_energy
    s = CrashSolver(m)
    s._E_ke()
    ke0 = s.E['ALLKE']
    orig = ib.forces
    cap = {}

    def wrap(sv, dt):
        f0 = sv.fint.clone()
        orig(sv, dt)
        cap['f'] = sv.fint - f0
    ib.forces = wrap
    f_old, u_old, W, Wc, fc_old = torch.zeros_like(s.u), s.u.clone(), 0., 0., torch.zeros_like(s.u)
    while s.t < T:
        s.step()
        du = s.u - u_old
        W += float((0.5 * (f_old + cap['f']) * du).sum())
        Wc += float((0.5 * (fc_old + s.fcont) * du).sum())
        f_old, fc_old, u_old = cap['f'], s.fcont.clone(), s.u.clone()
    E = s.E
    return (E['ALLIE'] + E['ALLKE'] + E['ALLCT']) / ke0, E['ALLCT'], -Wc, W, float(ib.eint.sum()), s.u


def test_bulk_viscosity_energy_trapezoid():
    r"""Energy balance of the hard Type25 impact with the two integrations of the bulk viscosity
    work.

    ALLCT equals the trapezoidal work of the contact forces with both options (1e-9), and the
    motion does not depend on the option.

    Notes
    -----
    Merged skin (the behaviour is the same with the tie). With ``bv_energy='end'`` the
    one-element Hex8R impactor books 0.046 mJ against 0.039 mJ of work of its nodal forces
    (balance +3.4 %); with ``'trapezoid'`` its internal energy equals that work and the balance
    is 1.1 % (0.36 % at half the time step). Until 2026-12 the balance with ``'end'`` was +27 %:
    Type25 also pushed the skin nodes 0.5 mm beside the impactor's face, and that shock raised
    the bulk viscosity."""
    r_end, ct_e, wc_e, w_e, ie_e, u_e = _energy_ratio('end')
    r_tr, ct_t, wc_t, w_t, ie_t, u_t = _energy_ratio('trapezoid')
    assert torch.equal(u_e, u_t)
    assert ct_e == pytest.approx(wc_e, rel=1e-9) and ct_t == pytest.approx(wc_t, rel=1e-9)
    assert r_end > r_tr + 0.02 and ie_e > 1.15 * w_e
    assert abs(r_tr - 1.) < 0.02 and ie_t == pytest.approx(w_t, rel=1e-3)


@pytest.mark.parametrize('released', [False, True])
def test_contact_mass_of_nodes_between_the_main_nodes(released):
    r"""Massless tied nodes anywhere on their main segments (not on its nodes): the contact mass is
    the force over the acceleration that the tie gives for a unit force on the node alone, which
    is what the contact time step needs; a node released by a rupture has its own mass again"""
    rng = np.random.default_rng(2)
    n = 2
    lo = np.array(_grid(n, 4., 0.) + _grid(n, 4., 2.))
    g = lambda i, j, k: k * (n + 1) ** 2 + j * (n + 1) + i
    conn = np.array([[g(i, j, 0), g(i + 1, j, 0), g(i + 1, j + 1, 0), g(i, j + 1, 0),
                      g(i, j, 1), g(i + 1, j, 1), g(i + 1, j + 1, 1), g(i, j + 1, 1)]
                     for j in range(n) for i in range(n)])
    top = conn[:, 4:]
    q = 0.3 + 3.4 * rng.random((4, 2))
    X = np.vstack([lo, np.c_[q, np.full(4, 2.)]])
    sec = np.arange(len(lo), len(X))
    tie = TiedType2(sec, top)
    m = CrashModel(X0=X, blocks=[Hex8R(conn, ElasticSolid(210000., 0.3, 7.85e-9))], rigid=[tie], T=1.,
                   added_mass=np.r_[np.zeros(len(lo)), np.full(4, 1e-7)])
    s = CrashSolver(m)
    assert float(s.mass[tie.sec].abs().max()) == 0.
    mc = contact_masses(s)
    assert ((tie.H > 1e-3).sum(1) >= 3).all()              # shared by the nodes of the segment
    for k, node in enumerate(tie.sec.tolist()):
        s.fcont.zero_()
        s.fcont[node, 2] = 1.
        a = torch.zeros_like(s.u)
        tie.update_acceleration(s, a, torch.zeros_like(a))
        assert float(a[node, 2]) * float(mc[node]) == pytest.approx(1., rel=1e-12)
    if released:
        i = torch.tensor([1])
        tie.tied[i] = False
        s.mass[tie.sec[i]] = tie.ms[i]
        mc = contact_masses(s)
        assert float(mc[tie.sec[1]]) == float(tie.ms[1]) > 0.


def test_contact_masses_of_chained_ties():
    r"""A sheet tied to a sheet that is tied to a third one: every contact mass is positive and at most the exact effective mass, `1 / (G M^{-1}
    G^T)_{ss}` with the weights `G` of the whole chain; the nodes of the first tie keep the formula of a single tie"""
    from crashproof.explicit.tie_groups import group_ties
    x = np.array(_grid(4, 4., 0.) + _grid(3, 3.3, 0.1, 0.35) + _grid(2, 1.9, 0.2, 0.8))
    lab = lambda n, first: np.array([[first + j * (n + 1) + i, first + j * (n + 1) + i + 1, first + (j + 1) * (n + 1) + i + 1, first + (j + 1) * (n + 1) + i]
                                     for j in range(n) for i in range(n)])
    low, mid, up = lab(4, 0), lab(3, 25), lab(2, 41)
    mat = lambda: ElasticPlaneStress(7e4, 0.3, 2.7e-9)
    ties = [TiedType2(np.unique(mid), low, dsearch=0.5), TiedType2(np.unique(up), mid, dsearch=0.5)]
    s = CrashSolver(CrashModel(X0=x, rot=np.ones(len(x), bool), blocks=[Shell4(c, 0.1, mat()) for c in (low, mid, up)], rigid=group_ties(ties, x)[0], T=1e-5))
    m = contact_masses(s)
    G = torch.eye(s.nn)
    for t in reversed(s.model.rigid):
        G[t.sec] = torch.einsum('nj,njk->nk', t.H, G[t.seg])
    own = s.mass > 0.
    assert own.sum() == 25
    exact = 1. / (G[:, own] ** 2 / s.mass[own]).sum(1)
    assert torch.allclose(m[:41], exact[:41], rtol=1e-12)
    assert bool((m[41:] > 0.2 * exact[41:]).all()) and bool((m[41:] <= exact[41:] * (1. + 1e-12)).all())
