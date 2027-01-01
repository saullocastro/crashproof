"""Compiled TYPE7 and TYPE24 contacts (:mod:`crashproof.explicit.fused_contact`) against the torch interfaces.

Every case runs with the torch and with the compiled interface; after every increment the displacements,
contact forces, energies, resultants, time steps, nodal stiffness, number of pairs and the history of every
secondary entity are compared (``run_pair`` of ``test_fused_contact.py``). The two sheets of that file (quadrilaterals and
triangles, starting within the gap) cover the options one after the other; nodes pushed deep into solid
faces cover the face that a TYPE24 node remembers. Further tests: the closed-form tests of ``test_contact.py`` and
``test_contact_extra.py`` with the compiled classes, hand-over, restart, repeated runs, the device-time mode and CUDA graphs.
"""
import math
import os
import sys
import warnings

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'tests')]

import test_fused_contact as tfc  # noqa: E402
import test_fused_tied as tft  # noqa: E402
from test_fused_contact import TOL, Masses, Truss, _sheets  # noqa: E402
from crashproof.explicit.contact import Surface, Type7  # noqa: E402
from crashproof.explicit.contact_extra import Type24  # noqa: E402
from crashproof.explicit.fused_contact import FusedType7, FusedType24, fuse_contacts, why_not  # noqa: E402
from crashproof.explicit.model import CrashModel, Prescribed  # noqa: E402
from crashproof.explicit.restart import load_restart, save_restart  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402

E = 1e5
OFFSET = 0.003          # largest offset of a hand-over; must stay within the gaps (see test_handover_offsets)
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='no CUDA device')
DEVICES = ['cpu', pytest.param('cuda', marks=cuda)]
C1, C4 = (0.01, 0.002, 1e-4, 1e-5, 1e-3), (0.1, 0.5)


def sheets(make, seed=0, idel=0, n=250, solid=False, lift=0., speed=1., **kw):
    r"""The two sheets of ``test_fused_contact.py`` with the contact ``make(lower, upper, both, nodes, **kw)`` between them;
    ``lift``: larger distance at the start (TYPE24 leaves out self-contact pairs that start within two gaps)"""
    X, segs, conn, border, thick, v, n1 = _sheets(seed)
    X[np.unique(segs[n1:]), 2] += lift
    v = speed * v
    m, k = 0.02, 3e3
    dt = 0.05 / math.sqrt(4 * k / m)
    blk = Masses(m * np.ones(len(X)), dt / 0.9, ne=len(segs),
                 kill={60: np.arange(n1, len(segs), 3), 120: np.arange(0, n1, 4)} if idel else None)

    def surf(a, b, name):
        t = np.zeros(b - a) if solid else thick[a:b]
        return Surface(segs[a:b], thick=t, kseg=E * thick[a:b], name=name,
                       elements=[(blk, np.arange(a, b), np.arange(b - a))] if idel else None)
    lower, upper, both = surf(0, n1, 'lower'), surf(n1, len(segs), 'upper'), surf(0, len(segs), 'both')
    ct = make(lower, upper, both, np.unique(segs[n1:]), rebuild_every=7, idel=idel, **kw)
    model = CrashModel(X0=X, blocks=[blk, Truss(conn, k, dt / 0.9)], contacts=[ct], v0=v, prescribed=[Prescribed(border, (0, 1, 2))],
                       T=1.)
    return model, ct, n


def t7(lower, upper, both, nodes, surface=True, own=False, **kw):
    r"""TYPE7 of the upper nodes on the lower sheet, or (``own``) of all nodes on both sheets"""
    kw = dict(dict(igap=1, stfac=1.3, stmin=1., stmax=1e9), **kw)
    if own:
        return Type7(np.unique(both.segs_np), both, secondary_surface=both if surface else None, **kw)
    return Type7(nodes, lower, secondary_surface=upper if surface else None, **kw)


def t24(lower, upper, both, nodes, mode='self', **kw):
    kw = dict(dict(stfac=1.3, stmin=1., stmax=1e9, stfac_mdt=0.2, fric=0.25), **kw)
    if mode == 'self':
        return Type24(both, **kw)
    if mode == 'sym':
        return Type24(lower, upper, **kw)
    if mode == 'extra':                                       # nodes of the lower sheet as further secondary nodes
        return Type24(lower, upper, nodes=np.arange(5, 40), node_surface=lower, **kw)
    return Type24(None, lower, nodes=nodes, node_surface=upper if mode == 'surface' else None, ks_nodes=2e3, **kw)


def deep(make, v=(3., 0.4, -4.), n=600, k=8.):
    r"""Heavy nodes driven through a sheet of soft solid faces and along it, deeper than half the size of a face"""
    g = np.linspace(-1., 1., 6)
    X1 = np.array([[x, y, 0.08 * x * x] for x in g for y in g])
    segs = np.array([[i * 6 + j, i * 6 + 6 + j, i * 6 + 7 + j, i * 6 + 1 + j] for i in range(5) for j in range(5)])
    rng = np.random.default_rng(3)
    X2 = np.c_[rng.uniform(-0.9, 0.3, 30), rng.uniform(-1.05, 1.05, 30), rng.uniform(0.09, 0.2, 30)]
    X, m = np.vstack((X1, X2)), 0.02
    ct = make(Surface(segs, thick=0., kseg=k), np.arange(36, 66))
    v0 = np.zeros_like(X)
    v0[36:] = v
    dt = 4e-4
    return CrashModel(X0=X, blocks=[Masses(m * np.ones(len(X)), dt / 0.9)], contacts=[ct], v0=v0,
                      prescribed=[Prescribed(np.arange(36), (0, 1, 2))], T=1.), ct, n


S7 = lambda **kw: lambda: sheets(t7, **kw)
S24 = lambda **kw: lambda: sheets(t24, **kw)
CASES7 = {
    'blend': S7(), 'blend_own': S7(own=True, seed=1), 'blend_nodamp': S7(vis_s=0., istf=2, seed=2),
    'blend_istf3_ks': S7(istf=3, ks=7e3, surface=False, igap=0, gap_min=0.035, seed=3),
    'blend_igap2': S7(igap=2, fscale_gap=1.2, gap_max=0.037, istf=4, seed=4),
    'blend_igap3': S7(igap=3, percent_mesh_size=0.05, istf=5, seed=5),
    'blend_gap_default': S7(igap=1000, istf=1, stfac=900., seed=6),
    'blend_inacti1': S7(inacti=1), 'blend_inacti2': S7(inacti=2, seed=1), 'blend_inacti5': S7(inacti=5, seed=2),
    'blend_inacti6': S7(inacti=6, seed=3), 'blend_idel_window': S7(idel=2, own=True, tstart=0.002, tstop=0.02, seed=5),
    'closest': S7(projection='closest', seed=8), 'closest_own_inacti5': S7(projection='closest', own=True, inacti=5, seed=1),
    'closest_inacti6': S7(projection='closest', inacti=6, idel=1, seed=2),
    'viscous': S7(fric=0.3), 'viscous_filter1': S7(fric=0.3, ifiltr=1, xfreq=0.6, vis_f=0.4, seed=1),
    'viscous_ifric1_filter3': S7(fric=0.2, ifric=1, C=C1, ifiltr=3, xfreq=20., own=True, seed=2),
    'viscous_nodamp_inacti5': S7(fric=0.3, vis_s=0., inacti=5, seed=3),
    'stick': S7(fric=0.3, iform=2), 'stick_ifric4_filter2': S7(fric=0.3, ifric=4, C=C4, iform=2, ifiltr=2, xfreq=0.01, seed=1),
    'stick_ifric1_idel': S7(fric=0.2, ifric=1, C=C1, iform=2, own=True, idel=2, istf=2, seed=2),
    'stick_inacti6': S7(fric=0.3, iform=2, inacti=6, seed=3), 'ifric4_only': S7(ifric=4, C=C4, iform=2, seed=4),
    'deep_blend': lambda: deep(lambda s, n: Type7(n, s, gap_min=0.09), k=2e3),
    'deep_stick': lambda: deep(lambda s, n: Type7(n, s, gap_min=0.09, fric=0.2, iform=2), k=2e3),
}
CASES24 = {
    'self_edges': S24(iedge=1, lift=0.06, speed=5.), # not seed 1: there a node is at the same distance (difference 0.0) from two segments with a common edge, and the round-off of torch
    # and of the compiled code choose another one (same force)
    'self': S24(lift=0.06, speed=5., inacti=0, seed=10, ifric=4, C=C4, ifiltr=3, xfreq=20.), 'sym': S24(mode='sym', seed=2, istf=2),
    'sym_edges_idel': S24(mode='sym', iedge=1, idel=2, istf=4, seed=5), 'nodes': S24(mode='nodes', istf=1, stfac=900., seed=3),
    'surface': S24(mode='surface', ifric=1, C=C1, ifiltr=1, xfreq=0.6, istf=5, seed=4),
    'extra_edges': S24(mode='extra', iedge=1, istf=3, vis_s=0.2, seed=6), 'istf7_window': S24(istf=7, lift=0.06, speed=5., tstart=0.006, tstop=0.014, seed=7),
    'gap_max': S24(mode='sym', gap_max_s=0.01, gap_max_m=0.012, igap0=1, fric=0., seed=9),
    'solid': S24(mode='sym', solid=True, seed=1), 'deep': lambda: deep(lambda s, n: Type24(None, s, nodes=n, vis_s=0.1)),
    'deep_fric': lambda: deep(lambda s, n: Type24(None, s, nodes=n, fric=0.3), v=(-1.5, 2., -5.)),
}
CASES = {**{'type7_' + k: c for k, c in CASES7.items()}, **{'type24_' + k: c for k, c in CASES24.items()}}


@pytest.mark.parametrize('name', sorted(CASES))
def test_compiled_equals_torch(name):
    r"""The compiled contact equals the torch one after every increment of each case: number of pairs and
    segments equal, all other quantities to 1e-12 relative (round-off; the torch closest points use a matrix
    product, whose sums are rounded in another order). Every case has contact."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        d, on, k = tfc.run_pair(name, cases=CASES)
    assert on > 10, name
    bad = {key: val for key, val in d.items() if not val < TOL}
    assert not bad, (name, bad)


def test_type24_keeps_deep_faces():
    r"""In the case ``deep`` nodes of the compiled contact stay on their face at more than half its size, where no
    new contact starts, so the comparison above covers the remembered face"""
    model, ct, n = CASES['type24_deep']()
    fuse_contacts(model)
    s, far = CrashSolver(model), 0
    for _ in range(n):
        s.step()
        p = ct.passes[0]
        on = p.sel >= 0
        far += int((p.pold[on] > p.depth[p.hseg[on]]).sum())
    assert type(ct) is FusedType24 and far > 100


def _compiled(monkeypatch, module, count):
    r"""The contacts of ``module`` are compiled: its solvers switch them, and tests that call an interface without a solver
    create the compiled class. An interface with a method of its own stays in torch"""
    def new(model, *a, **kw):
        if not any('_penetration' in c.__dict__ for c in model.contacts):
            count.append(fuse_contacts(model))
        return CrashSolver(model, *a, **kw)
    monkeypatch.setattr(module, 'CrashSolver', new)
    if module.__name__ == 'test_contact':
        def type7(*a, **kw):
            count.append(1)
            return FusedType7(*a, **kw)
        monkeypatch.setattr(module, 'Type7', type7)


CLOSED = [('test_contact', 'test_drop_on_plate_rebound', ('type7',)), ('test_contact', 'test_block_sliding_with_friction', ('type7_viscous',)),
          ('test_contact', 'test_block_sliding_with_friction', ('type7_incremental',)),
          ('test_contact', 'test_rigid_motion_invariance_and_balance', ('type7',)), ('test_contact', 'test_folding_strip_self_contact', ('type7',)),
          ('test_contact', 'test_type7_nodal_stiffness_tangent_and_distribution', ()),
          ('test_contact', 'test_type7_radioss_projection_lateral_force_near_diagonal', ()),
          ('test_contact', 'test_type7_radioss_projection_sums_segments', ()), ('test_contact', 'test_type7_repeated_secondary_nodes', ()),
          ('test_contact_extra', 'test_type24_static_penetration_weight', ()), ('test_contact_extra', 'test_type24_rebound_energy', ()),
          ('test_contact_extra', 'test_type24_friction_stick_slip', (0.5,)), ('test_contact_extra', 'test_type24_friction_stick_slip', (1.5,)),
          ('test_contact_extra', 'test_type24_solid_face_contact_history', ()),
          ('test_contact_extra', 'test_type24_edge_to_edge_crossing_plates', ()),
          ('test_rigid_contact_dt', 'test_impact_with_massless_rigid_nodes', ('type7', 'node')),
          ('test_contact_masses_tied', 'test_impact_on_tied_massless_nodes', ('type7',)),
          ('test_contact_masses_tied', 'test_impact_on_tied_massless_nodes', ('type24',)),
          ('test_contact_beside', 'test_type24_remembered_face', ())]


@pytest.mark.parametrize('module,name,args', CLOSED)
def test_closed_forms_with_compiled(module, name, args, monkeypatch):
    r"""The Type7 and Type24 tests of other files (closed forms, balance, energy) pass with the compiled contacts, with their own
    references and tolerances"""
    import importlib
    m, count = importlib.import_module(module), []
    _compiled(monkeypatch, m, count)
    getattr(m, name)(*args)
    assert sum(count) > 0


STATE = ('ft', 'side', 'hseg', 'p0', 'pold', 'kold', 'kimp', 'sel', 'out', '_pimp')


def same(a, b, tol=0.):
    r"""Motion, contact forces and history of two solvers equal, bit for bit (``tol`` 0) or to ``tol`` relative"""
    def eq(x, y, k):
        x, y = torch.nan_to_num(x.double(), posinf=-1.), torch.nan_to_num(y.double(), posinf=-1.)
        ok = torch.equal(x, y) if tol == 0. else tfc._rel(x, y) <= tol
        assert ok, k
    for k in ('u', 'v', 'fcont'):
        eq(getattr(a, k), getattr(b, k), k)
    for c, d in zip(a.model.contacts, b.model.contacts):
        for k in ('stifn', 'f_prev', 'impulse_n', 'impulse_t'):
            eq(getattr(c, k), getattr(d, k), k)
        for k, x in c.history().items():
            assert math.isclose(x, d.history()[k], rel_tol=tol, abs_tol=tol) or x == d.history()[k], k
        for p, q in zip(c.passes, d.passes):
            for k in STATE:
                if k in p.__dict__ and (tol == 0. or k not in ('sel', 'out')):
                    eq(getattr(p, k), getattr(q, k), k)


SOME = ['type7_blend_own', 'type7_closest_own_inacti5', 'type7_stick_ifric1_idel', 'type7_viscous', 'type24_sym_edges_idel', 'type24_deep']


def _solver(name, device='cpu', **kw):
    model, _, n = CASES[name]()
    assert fuse_contacts(model, strict=True) == 1
    return CrashSolver(model, device=device, **kw), min(n, 250)


def _go(s, n):
    for _ in range(n):
        s.step()
    return s


@pytest.fixture
def reproducible():
    r"""Reproducible sums of the springs on CUDA (no effect on the CPU)"""
    from crashproof.explicit.determinism import set_deterministic
    add = torch.Tensor.index_add_
    from crashproof.explicit.contact import segmented_sum

    def index_add_(self, dim, idx, val, **kw):
        if not self.is_cuda or dim != 0 or kw or not self.is_floating_point():
            return add(self, dim, idx, val, **kw)
        return self.add_(segmented_sum(idx, val.reshape(len(idx), -1), self.shape[0]).reshape(self.shape))
    prev = set_deterministic(True)
    torch.Tensor.index_add_ = index_add_
    yield
    torch.Tensor.index_add_ = add
    set_deterministic(prev)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('name', SOME)
def test_runs_repeat_bit_for_bit(name, device, reproducible):
    r"""Two runs, on the CPU with another number of threads, are equal bit for bit: the sums have a fixed order"""
    nt = torch.get_num_threads()
    a, n = _solver(name, device)
    _go(a, n)
    try:
        torch.set_num_threads(1 if nt > 1 else 2)
        b = _go(_solver(name, device)[0], n)
    finally:
        torch.set_num_threads(nt)
    assert a.model.contacts[0].energy != 0.
    same(a, b)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('name', SOME)
def test_restart(name, device, tmp_path, reproducible):
    r"""A run continued from a restart file equals the uninterrupted run bit for bit. The compiled contact also continues the file of a
    torch run, to 1e-10 relative"""
    a, n = _solver(name, device)
    _go(a, 100)
    save_restart(a, str(tmp_path / 'a.rst'))
    b = _solver(name, device)[0]
    load_restart(b, str(tmp_path / 'a.rst'))
    b.model.blocks[0].inc = a.model.blocks[0].inc
    same(_go(a, n - 100), _go(b, n - 100))
    t = CrashSolver(CASES[name]()[0], device=device)
    save_restart(_go(t, 100), str(tmp_path / 't.rst'))
    c = _solver(name, device)[0]
    load_restart(c, str(tmp_path / 't.rst'))
    same(_go(c, n - 100), a, 1e-10)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('name', ['type7', 'type24'])
def test_device_time_mode(name, device, reproducible):
    r"""The device-time mode takes the compiled Type7 and Type24 and equals the default mode bit for bit; the torch contacts are
    refused with their name"""
    def new(**kw):
        m = tft.tied_model(name)[0]
        for c in m.contacts:
            c.fric, c.inacti = 0.2, 5
        return CrashSolver(tft._fuse_all(m), device=device, **kw)
    a, b = _go(new(device_time=True), 300), _go(new(device_time=False), 300)
    assert a.device_time and not b.device_time
    assert a.model.contacts[0].npairs > 0 or a.model.contacts[0].energy != 0.
    same(a, b)
    m = tft.tied_model(name)[0]
    from crashproof.explicit.fused_shell import fuse_model
    assert fuse_model(m, strict=True) == len(m.blocks)
    with pytest.raises(ValueError, match='contact Type'):
        CrashSolver(m, device=device, device_time=True)


@cuda
@pytest.mark.parametrize('name', ['type7', 'type24'])
def test_cuda_graphs(name, reproducible):
    r"""An increment replayed from CUDA graphs equals the device-time mode bit for bit. The nodal arrays of the contact are not
    copied back, and the graphs are captured again only when a list grows"""
    def new(graph):
        return CrashSolver(tft._fuse_all(tft.tied_model(name)[0]), device='cuda', device_time=True, cuda_graph=graph)
    a, b = _go(new(True), 300), _go(new(False), 300)
    same(a, b)
    g, c = a._graph, a.model.contacts[0]
    assert g.replays > 200 and c.energy != 0.
    assert not {k for ph in g.changed.values() for k in ph} & {(id(c), k) for k in ('stifn', 'f_prev', 'u_prev')}


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('fric,inacti', [(0., 1000), (0.3, 1000), (0., 5)])
def test_handover_offsets(fric, inacti, device):
    r"""Penetration offsets and friction forces of a hand-over (``pimp``, ``ft``, set after the set-up as
    :func:`~crashproof.explicit.handover.apply_state` does): the compiled Type7 equals the torch one to 1e-12 (5e-12 on a GPU), drops
    the offset of a node that leaves the contact, and returns the same last pair forces"""
    # On a GPU the friction force differs by 6e-14 after one increment, by 1.04e-12 after 50, and stays there up to 250
    tol = 5. * TOL if device == 'cuda' else TOL
    out = []
    for fused in (False, True):
        model, ct, _ = sheets(t7, seed=2, fric=fric, iform=2, inacti=inacti)
        if fused:
            assert fuse_contacts(model) == 1
        s = CrashSolver(model, device=device)
        p = ct.passes[0]
        x = OFFSET * torch.sin(torch.arange(len(p.sec), device=s.dev, dtype=torch.float64))
        p.pimp, p.xcap = x, OFFSET
        if fric:
            p.ft[:] = x[:, None]
        out.append((s, ct, p))
    (s0, c0, p0), (s1, c1, p1) = out
    left = 0
    for _ in range(250):
        s0.step()
        s1.step()
        assert c0.npairs == c1.npairs
        q = torch.zeros_like(p1.pimp) if p0.pimp is None else p0.pimp
        assert torch.equal(p1.pimp, q)
        left += int((q == 0).sum())
        for a, b in ((s1.u, s0.u), (s1.fcont, s0.fcont), (p1.ft, p0.ft), (c1.stifn, c0.stifn)):
            assert tfc._rel(a, b) < tol
        for a, b in ((p1.fn_last, p0.fn_last), (p1.ft_last, p0.ft_last)):
            if b is not None:
                f = [torch.zeros(len(p0.sec), v.dim() and v[0].numel(), dtype=v.dtype, device=v.device).index_add_(0, i, v.reshape(len(i), -1))
                     for i, v in (a, b)]
                assert tfc._rel(*f) < tol
    assert s0.inc == s1.inc == 250 and s0.t > 0.       # an offset beyond the gap would stop both runs
    assert c0.energy != 0. and left > 0


@pytest.mark.parametrize('module,name', [('test_handover_v2', 'pimp'), ('test_handover_type24', 'sym')])
def test_state_files(module, name):
    r"""The hand-over functions treat the compiled classes as the torch ones"""
    from crashproof.explicit import handover as h
    a, b = (sheets(t7)[1], sheets(t24)[1])
    fuse_contacts(CrashModel(X0=np.zeros((1, 3)), blocks=[], contacts=[a, b], T=1.))
    assert type(a) is FusedType7 and type(b) is FusedType24
    assert h._is_type7(a) and not h._is_type25(a) and h._is_type25(b) and not h._is_type7(b)


def test_why_not():
    r"""``why_not`` names what stays in torch: a TYPE24 coupled with a cohesive interface (TYPE7 has a compiled coupling)"""
    model, ct, _ = sheets(t24)

    class Glue:                                               # a block with coupled contacts, as CohesiveContact
        contacts = [ct]
    model.blocks.append(Glue())
    report = []
    assert fuse_contacts(model, report=report) == 0 and 'cohesive' in report[0] and type(ct) is Type24
    with pytest.raises(NotImplementedError, match='cohesive'):
        fuse_contacts(model, strict=True)
    t = sheets(t7)[1]
    assert not why_not(Type7([0], t.main_surf, igap=3))
    model.contacts = Glue.contacts = [t]
    assert fuse_contacts(model, strict=True) == 1


@pytest.mark.parametrize('compiled', [False, True])
def test_mesh_size_default(compiled):
    r"""``igap`` 3 with ``percent_mesh_size`` 0 takes the default 0.4 of the Radioss Reference Guide (``/INTER/TYPE7``): the gaps, the
    forces and the energy are those of a run with 0.4, and finite. Without a secondary surface there is no mesh size: an error at the set-up."""
    out = []
    for q in (0., 0.4, 0.05):
        model, ct, _ = sheets(t7, igap=3, percent_mesh_size=q, gap_min=0.01, fscale_gap=3., seed=5)
        if compiled:
            assert fuse_contacts(model) == 1
        s = CrashSolver(model, device_time=False)
        for _ in range(30):
            s.step()
        out.append((s.u.clone(), s.E['ALLCT']))
    assert torch.equal(out[0][0], out[1][0]) and out[0][1] == out[1][1] != 0. and bool(torch.isfinite(out[0][0]).all())
    assert not torch.equal(out[0][0], out[2][0])
    model, _, _ = sheets(t7, igap=3, surface=False, ks=7e3)
    with pytest.raises(ValueError, match='secondary_surface'):
        CrashSolver(model)
