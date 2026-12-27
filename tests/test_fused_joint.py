r"""Compiled joints (:mod:`crashproof.explicit.fused_joint`, springs without mass of :mod:`crashproof.explicit.fused_line`)
against the torch blocks.

Two clamped sheets of compiled shells, 4 mm apart, whose free ends are torn off each other, are joined by the block of each case:
ties with rupture (:data:`TIES`), point fasteners (:data:`FAST`), springs and dashpots without mass (:data:`SPRINGS`), fasteners with
pretension (:data:`BOLTS`), a cohesive interface, also with the contact of its released layers (:data:`COHESIVE`), and several of
them together with a contact, a rigid body, damping and a sensor (:data:`MIXED`).

- the forces, states and time steps of one increment from the same state (1e-12), and whole runs with rupture (:data:`TOL`);
- rupture in the same increment;
- device-time mode against the default mode, bit for bit on the CPU, and its increment recorded and repeated;
- restart half way, also from the file of a torch run; sections; thread count; batches.
"""
import math
import os
import sys
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from crashproof.explicit import fused_joint as fj  # noqa: E402
from crashproof.explicit import fused_line as fl  # noqa: E402
from crashproof.explicit.batch_models import BatchSolver  # noqa: E402
from crashproof.explicit.cohesive import BilinearTractionSeparation  # noqa: E402
from crashproof.explicit.cohesive_contact import CohesiveContact  # noqa: E402
from crashproof.explicit.contact import Type7, Surface  # noqa: E402
from crashproof.explicit.damping import RayleighDamping, add_damping  # noqa: E402
from crashproof.explicit.fastener import FastenerLaw, Fasteners  # noqa: E402
from crashproof.explicit.fused_contact import CompiledContact, fuse_contacts  # noqa: E402
from crashproof.explicit.fused_rigid import fuse_rigid  # noqa: E402
from crashproof.explicit.fused_shell import fuse_model  # noqa: E402
from crashproof.explicit.joint_sum import start_joints  # noqa: E402
from crashproof.explicit.model import Amplitude, CrashModel, Prescribed  # noqa: E402
from crashproof.explicit.plane_stress import J2JohnsonCookPlaneStress, JohnsonCookHardening  # noqa: E402
from crashproof.explicit.pretension import FastenerCut, PretensionSection, add_pretension  # noqa: E402
from crashproof.explicit.restart import load_restart, save_restart  # noqa: E402
from crashproof.explicit.rigid import RigidBody  # noqa: E402
from crashproof.explicit.sections import Section, attach_sections  # noqa: E402
from crashproof.explicit.sensors import TimeSensor  # noqa: E402
from crashproof.explicit.shell4 import Shell4  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402
from crashproof.explicit.spring import Spring4, Spring13, SpringLaw  # noqa: E402
from crashproof.explicit.tied_rupture import TiedType2Rupture  # noqa: E402
from test_device_loads import _CpuGraph  # noqa: E402

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='no CUDA')
DEVICES = ['cpu', pytest.param('cuda', marks=cuda)]
E, NU, RHO = 2.1e5, 0.3, 7.85e-9
N = 300
#: state of the joints that is compared
STATE = ('f', 'm', 'u', 'phi', 'd', 'crit', 'ubar0', 'ubar_max', 'F0', 'eint', 'edis', 'ese', 't_fail', 'initiated', 'active', 'R',
         'xprev', '_Fn_old', 'delta', 'dn', 'dtg', 'sig_n', 'sig_t', 'sig_eq', '_fn_old', '_fs_old', 'dl', 'ey',
         'p_s', 'p_m', 'trac', 'kappa', 'D', 'failed', 'bond', 'lam_t', 'lam_r')
JOINTS = (Fasteners, TiedType2Rupture, Spring4, Spring13, CohesiveContact)

SN, ST = ([0., 0.2, 1.], [300., 320., 200.]), ([0., 0.3, 1.], [250., 260., 150.])


def tie(**kw):
    r"""Ties of every second inner node of the upper sheet"""
    q = dict(k=2e4, area=4., dn_max=0.1, dt_max=0.15, dsearch=8.)
    q.update(kw)

    def make(a, b):
        up = np.unique(b.conn)[7::2]
        return [TiedType2Rupture(up, a.conn, q.get('sn', SN), q.get('st', ST), **{k: v for k, v in q.items() if k not in ('sn', 'st')})]
    return make


def fast(*law, surfaces=0, pts=((6., 3., 2.), (12.3, 7.1, 2.), (21., 5., 2.), (27.4, 2.2, 2.)), radius=4., **kw):
    r"""Fasteners at the points ``pts``; ``surfaces=1``: a second layer to a third surface, the lower sheet again"""
    opt = {k: kw.pop(k) for k in ('combine_dt', 'weighting') if k in kw}

    def make(a, b):
        s = [a.conn, b.conn] if not surfaces else [a.conn, b.conn, a.conn]
        return [Fasteners(np.array(pts), s, FastenerLaw(*law, **kw), radius=radius, sort=not surfaces, **opt)]
    return make


def springs(kind):
    r"""Springs without mass between facing nodes, and dashpots on some of them"""
    L = SpringLaw
    x = np.array([-2., -0.2, 0., 0.2, 2.])

    def make(a, b):
        lo, up = np.unique(a.conn), np.unique(b.conn)
        p = lambda i: np.stack((lo[i], up[i]), 1)
        i = np.arange(7, len(lo))
        if kind == 's4':
            return [Spring4(p(i[::3]), 0., L(K=2e3, C=0.01, dmax=0.05)), Spring4(p(i[::6]), 0., L(K=0., C=0.03)),
                    Spring4(p(i[1::3]), 0., L(K=4e3, fct=(x, 400. * np.tanh(5. * x)), H=1), ileng=False)]
        lin = [L(K=3e3), L(K=2e3, C=0.01), L(K=2e3, dmin=-0.1, dmax=0.1), L(K=2e4), L(K=4e4), L(K=4e4)]
        return [Spring13(p(i[::3]), 0., 0., lin), Spring4(p(i[::6]), 0., L(K=1e3, C=0.02)),
                Spring13(p(i[1::3]), 0., 0., [L(K=2e3, C=0.01)] * 3 + [L(K=1e4, C=0.05)] * 3)]
    return make


def coh(law=None, **kw):
    r"""Cohesive interface between the two sheets, damaged at 30 MPa and released at 0.2 mm"""
    q = dict(EN=1e3, ES=8e2, TN=30., TS=30., GIC=3., GIIC=4., eta=1.6)
    q.update(law or {})
    opt = dict(dsearch=8., layer_contact=False)
    opt.update(kw)
    return lambda a, b: [CohesiveContact(b.conn, a.conn, BilinearTractionSeparation(**q), **opt)]


def coh_two(a, b):
    r"""Two interfaces, one per half of the upper sheet, coupled with one contact"""
    ct = Type7(np.unique(b.conn), Surface(a.conn, thick=4., kseg=E * 1.), igap=1000, gap_min=4., vis_s=0.05, fric=0.2)
    law = dict(TS=8., GIIC=0.8)
    half = lambda i: SimpleNamespace(conn=b.conn[i])
    return coh(law, offset='normals', contacts=[ct])(a, half(slice(0, 16))) + coh(law, contacts=[ct])(a, half(slice(16, None)))


TIES = {'tie_both': tie(), 'tie_sum': tie(rupt=1, sr=([0., 1e6, 1e8], [1., 1.1, 1.5]), scale_rate=2., scale_stress=0.9, scale_dist=1.5),
        'tie_open': tie(isym=1, ifiltr=1, alpha=0.6, dt_max=0.3), 'tie_const': tie(sn=([0.], [150.]), st=([0.], [120.])),
        'tie_stiff': tie(k=2e5, sn=([0.], [1e6]), st=([0.], [1e6]), dn_max=1e20, dt_max=1e20)}
SHEAR = dict(fn_max=600., fs_max=400.)
FAST = {'f_elastic': fast(5e3, 3e3, 2e4, 3e4), 'f_linear': fast(5e3, 3e3, du_f=0.3, **SHEAR),
        'f_exp': fast(5e3, 3e3, 1e4, 1e4, du_f=0.4, evolution='exponential', alpha=2., a=1.5, b=1., **SHEAR),
        'f_energy': fast(5e3, 3e3, 2e4, 3e4, evolution='energy', G=60., mr_max=900., mt_max=700., ar=1., at=3., **SHEAR),
        'f_none': fast(5e3, 3e3, evolution='none', **SHEAR),
        'f_partial': fast(5e3, 3e3, 2e4, 3e4, du_f=0.2, motion=(1, 2, 3, 4, 5, 6), affected=(1, 2, 3), **SHEAR),
        'f_layers': fast(5e3, 3e3, 1e3, 1e3, surfaces=1, du_f=0.3, combine_dt=False, weighting='linear', **SHEAR)}
SPRINGS = {'s4': springs('s4'), 's13': springs('s13')}
LAYERS = dict(t_main=4., t_sec=4., layer_contact='auto', law=dict(TS=8., GIIC=0.8))
COHESIVE = {'c_filtered': coh(), 'c_rotations': coh(offset='rotations', combine_dt=False), 'c_main': coh(offset='main', law=dict(mixed='power')),
            'c_normals': coh(offset='normals'), 'c_noframe': coh(frame_terms=False), 'c_layers': coh(**LAYERS), 'c_closest': coh(**LAYERS),
            'c_two': coh_two, 'c_mixed': coh(**LAYERS)}
#: layers that are pressed together while the interface shears off, with the automatic contact between them
PRESSED = ('c_layers', 'c_closest', 'c_two', 'c_mixed')
BOLTS = ('pre_force', 'pre_adjust')
MIXED = ('mixed', 'c_mixed')
CASES = list(TIES) + list(FAST) + list(SPRINGS) + list(COHESIVE) + list(BOLTS) + ['mixed']
#: cases that lose joints in the increments compared
BREAK = ('tie_both', 'tie_sum', 'tie_open', 'tie_const', 'f_linear', 'f_exp', 'f_energy', 'f_none', 'f_layers', 's4', 's13', 'mixed') + tuple(COHESIVE)
#: largest difference of a run of ``N`` increments from the torch blocks, over the largest entry of each quantity
TOL = 1e-8


def sheets(speed=8e4, nx=8, ny=4, h=4., t=1.):
    r"""Two sheets of ``Shell4``, clamped at ``x = 0``; the free end of the upper one is thrown up and sideways"""
    x, y = np.meshgrid(h * np.arange(nx + 1), h * np.arange(ny + 1), indexing='ij')
    i = np.arange(x.size).reshape(x.shape)
    c = np.stack((i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]), 2).reshape(-1, 4)
    n = x.size
    X = np.c_[np.r_[x.ravel(), x.ravel()], np.r_[y.ravel(), y.ravel()], np.r_[np.zeros(n), np.full(n, 4.)]]
    X[n:, :2] += 0.1 * np.sin(X[n:, 1::-1])
    v0 = np.zeros_like(X)
    v0[n:, 2] = speed * (X[n:, 0] / X[:, 0].max()) ** 2
    v0[n:, 0] = 0.4 * v0[n:, 2]
    mat = lambda: J2JohnsonCookPlaneStress(E, NU, RHO, JohnsonCookHardening(250., 400., 0.4))
    return CrashModel(X0=X, rot=np.ones(2 * n, bool), v0=v0, T=1e-3, blocks=[Shell4(c, t, mat(), N=3), Shell4(c + n, t, mat(), N=3)],
                      prescribed=[Prescribed(np.nonzero(X[:, 0] < 0.1)[0], tuple(range(6)))])


def model(name, fused=True, **kw):
    r"""Model of the case ``name``, its joints and the contact of its layers in torch or compiled; everything else is compiled"""
    if name in PRESSED:
        kw['speed'] = -0.5 * kw.get('speed', 8e4)
    m = sheets(**kw)
    a, b = m.blocks
    if name in BOLTS:
        m.v0 *= 0.1
        m.blocks += fast(5e3, 3e3, 1e4, 1e4, du_f=0.3, **SHEAR)(a, b)
        ramp = lambda t: Amplitude('table', t=[0., t], f=[0., 1.])
        q = PretensionSection(FastenerCut(m.blocks[2], [0, 2]), (300., 200.), amplitude=ramp(2e-5), t_lock=6e-5, damping_ratio=0.2) \
            if name == 'pre_force' else PretensionSection(FastenerCut(m.blocks[2], [1]), mode='adjust', adjust=0.05, amplitude=ramp(5e-5))
        add_pretension(m, q)
    elif name in MIXED:
        if name in COHESIVE:
            m.blocks += COHESIVE[name](a, b) + fast(5e3, 3e3, du_f=0.2, **SHEAR)(a, b)
        else:
            m.blocks += tie()(a, b) + fast(5e3, 3e3, du_f=0.2, **SHEAR)(a, b) + springs('s4')(a, b)
        n = len(m.X0) // 2
        end = np.nonzero(m.X0[n:, 0] > 31.)[0] + n
        # the main node is moved to the centre of mass: the node next to it, or the shells at it would be distorted (unstable)
        c = np.linalg.norm(m.X0[end] - m.X0[end].mean(0), axis=1).argmin()
        m.rigid = [RigidBody(end[c], np.delete(end, c), mass=1e-6)]
        m.contacts = [Type7(np.arange(n), Surface(b.conn, 1., E * 1.), gap_min=1.5)]
        m.monitors = [TimeSensor(2e-5, 1e-4)]
        add_damping(m, RayleighDamping(alpha=2e3))
    else:
        m.blocks += {**TIES, **FAST, **SPRINGS, **COHESIVE}[name](a, b)
    layers = [c for q in m.blocks if isinstance(q, CohesiveContact) for c in q.layer_contacts(m) or q.contacts]
    layers = list(dict.fromkeys(layers))
    m.contacts = list(m.contacts) + layers
    for c in layers:
        c.projection = 'closest' if name == 'c_closest' else c.projection
    keep = [] if fused else [q for q in m.blocks if type(q) in JOINTS]
    blocks, m.blocks = m.blocks, [q for q in m.blocks if not any(q is k for k in keep)]
    assert fuse_model(m, strict=True) == len(m.blocks)
    m.blocks = blocks
    if fused or not layers:
        fuse_contacts(m)
        assert all(isinstance(c, CompiledContact) for c in m.contacts)
    fuse_rigid(m)
    return m


def solver(name, fused=True, n=0, device='cpu', **kw):
    r"""Solver of a case after ``n`` increments"""
    s = CrashSolver(model(name, fused), device=device, **kw)
    for _ in range(n):
        s.step()
    return s


def state(s, first=0):
    r"""Copies of the motion, the forces, the energies and the state of the blocks from ``first`` on"""
    out = {k: getattr(s, k) for k in ('u', 'v', 'w', 'a', 'rf', 'fint', 'mint')}
    for i, b in enumerate(s.model.blocks[first:]):
        out.update({'%d.%s' % (i, k): getattr(b, k) for k in STATE if torch.is_tensor(getattr(b, k, None))})
        if isinstance(b, (Spring4, Spring13)):
            out.update({'%d.st.%s' % (i, k): v for k, v in b.st.items() if k != 'e'})
    for i, w in enumerate(s.model.walls):
        out.update({'w%d.%s' % (i, k): getattr(w, k) for k in ('T', 'delta', 'delta_dot', 'ddot') if hasattr(w, k)})
        out['w%d.work' % i] = torch.tensor([float(w.work)])
    for i, c in enumerate(s.model.contacts):
        if getattr(c, 'cohesive_links', None):
            out.update({'c%d.%s' % (i, k): torch.tensor([float(getattr(c, k, 0.))]) for k in ('energy', 'n_release_offset', 'max_release_offset')})
            out['c%d.pc' % i] = getattr(c.passes[0], 'pc', torch.zeros(len(c.passes[0].sec)))
    out['E'] = torch.tensor([float(s.E[k]) for k in sorted(s.E)] + [float(s.t), float(s.dt)])
    return {k: v.detach().cpu().clone() for k, v in out.items()}


def differences(a, b):
    r"""Largest difference of each quantity over its largest value (energies of elements: over 1e-6 of the energies of the model at
    least; flags: number of different entries)"""
    assert a.keys() == b.keys()
    d, floor = {}, 1e-6 * float(a['E'][:-2].abs().max()) if 'E' in a else 0.
    for k in a:
        x, y = a[k].double(), b[k].double()
        assert torch.equal(torch.isnan(x), torch.isnan(y)), k
        x, y = torch.nan_to_num(x), torch.nan_to_num(y)
        d[k] = float((x - y).abs().max()) / (1. if a[k].dtype == torch.bool else max(
            float(x.abs().max()), floor if k.endswith(('eint', 'edis', 'ese')) else 0., 1e-12))
    return d


def close(a, b, tol):
    bad = {k: v for k, v in differences(a, b).items() if not v <= tol}
    assert not bad, bad


@pytest.mark.parametrize('name', CASES)
def test_one_increment(name, tmp_path):
    r"""One increment from the same state, before, during and after the rupture: the forces, the state of the joints and the
    time steps of the torch blocks to 1e-12 of the largest entry"""
    s, path = solver(name, False), str(tmp_path / 'a.rst')
    for n in (40, 80, 120, 200):
        while s.inc < n:
            s.step()
        save_restart(s, path)
        c = solver(name)
        load_restart(c, path)
        out = []
        for q in (s, c):
            q.u.add_(q.v * q.dt)
            q.fint.zero_()
            for b in q.model.blocks[2:]:
                b.forces(q, q.dt)
            start_joints(q)
            dt = [b.stable_dt_current(q).clone() for b in q.model.blocks[2:]]
            st = state(q, 2)
            out.append({**{k: v for k, v in st.items() if k == 'fint' or k[0].isdigit()},
                        **{'dt%d' % i: torch.where(torch.isfinite(d), d, torch.full_like(d, math.nan)) for i, d in enumerate(dt)}})
        # the force C dx / dt of a dashpot has the round-off of the length of the spring, 1e-15 L, over the small dx
        close(*out, 1e-11 if name in ('s4', 's13', 'mixed') else 1e-12)
        load_restart(s, path)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('name', CASES)
def test_run_equals_torch(name, device):
    r"""Runs with rupture: the motion, the energies and the state of the torch blocks, the same joints lost in the same increments"""
    s, c, lost = solver(name, False, device=device), solver(name, device=device, device_time=False), []
    for _ in range(N if name != 'c_mixed' else 160):               # its round-off grows after 175: 1e-14 in v0 gives 1e-9 at 200
        s.step()
        c.step()
        lost.append([[int((~b.active).sum()) for b in q.model.blocks[2:]] for q in (s, c)])
    assert all(a == b for a, b in lost)
    assert (sum(lost[-1][1]) > 0) == (name in BREAK)
    close(state(s), state(c), TOL)


@pytest.mark.parametrize('device, graph', [('cpu', False), pytest.param('cuda', False, marks=cuda), pytest.param('cuda', True, marks=cuda)])
@pytest.mark.parametrize('name', CASES)
def test_device_time(name, device, graph):
    r"""Time increment kept on the device, and replayed CUDA graphs: the states of the default mode, bit for bit on the CPU"""
    s = solver(name, True, N, device, device_time=True, cuda_graph=graph)
    assert s.device_time and (not graph or s._graph.replays > 0)
    close(state(solver(name, True, N, device, device_time=False)), state(s), 0. if device == 'cpu' else TOL)


@pytest.mark.parametrize('name', CASES)
def test_increment_can_be_replayed(name):
    r"""The increment recorded once and repeated equals the default run bit for bit, on the CPU; a read by the host is an error"""
    s = solver(name, device_time=True)
    s.model.T = 1.5e-4
    s._to_device_time()
    s._graph = g = _CpuGraph(s)
    with mock.patch.object(torch.cuda, 'synchronize'), mock.patch.object(torch.cuda, 'graph_pool_handle'):
        s.run()
    r = solver(name, device_time=False)
    r.model.T = 1.5e-4
    r.run()
    assert g.replays > 0.8 * s.inc
    close(state(r), state(s), 0.)


@pytest.mark.parametrize('mode', ['default', 'device'])
@pytest.mark.parametrize('name', CASES)
def test_restart(name, mode, tmp_path):
    r"""A run continued from a restart file equals the uninterrupted run bit for bit; the file of a torch run continues with
    compiled joints"""
    path, kw = str(tmp_path / 'a.rst'), dict(device_time=mode == 'device')
    ref = state(solver(name, True, 200, **kw))
    for fused, tol in ((True, 0.), (False, TOL)):
        save_restart(solver(name, fused, 100, **(kw if fused else {})), path)
        s = solver(name, True, 0, **kw)
        load_restart(s, path)
        for _ in range(100):
            s.step()
        close(ref, state(s), tol)


@pytest.mark.parametrize('name', ['tie_both', 'f_linear', 's13', 'mixed', 'c_normals', 'c_mixed'])
def test_threads(name):
    r"""The results do not depend on the number of threads (more joints than the smallest parallel loop)"""
    n0, out = torch.get_num_threads(), []
    try:
        for n in (1, 3):
            torch.set_num_threads(n)
            s = CrashSolver(model(name, nx=24, ny=12))
            for _ in range(60):
                s.step()
            out.append(state(s))
    finally:
        torch.set_num_threads(n0)
    close(*out, 0.)


@pytest.mark.parametrize('name', ['f_linear', 'f_layers', 's4'])
def test_section(name):
    r"""A section through the joints gives the force of the torch blocks"""
    out = []
    for fused in (False, True):
        m = model(name, fused)
        blk = m.blocks[2]
        sec = Section(np.arange(len(m.X0) // 2, len(m.X0)), [(blk, np.arange(0, getattr(blk, 'ne', 4), 2))], iframe=3)
        attach_sections(m, [sec])
        m.monitors = [sec]
        s = CrashSolver(m)
        for _ in range(100):
            s.step()
        out.append([np.array([h[1][k] for h in sec.history]) for k in ('F', 'Mg')])
    for a, b in zip(*out):
        assert np.abs(a).max() > 0. and np.abs(a - b).max() < TOL * np.abs(a).max()


@pytest.mark.parametrize('mode', ['default', 'device', pytest.param('graph', marks=cuda)])
@pytest.mark.parametrize('name', [c for c in CASES if c not in BOLTS])
def test_batch(name, mode):
    r"""Three designs with other speeds and thicknesses in a batch: each equals its own run bit for bit"""
    kw = [dict(speed=v, t=t) for v, t in ((8e4, 1.), (6e4, 1.), (9e4, 1.2))]
    dev = dict(device='cuda' if mode == 'graph' else 'cpu', device_time=mode != 'default')

    def designs():
        out = [model(name, **q) for q in kw]
        for m in out:
            m.T = 1e-4
        return out
    s = BatchSolver(designs(), **dev, **(dict(cuda_graph=True) if mode == 'graph' else {}))
    s.run()
    if mode == 'default':                                      # one increment for all designs
        assert all(float(v.t) == 1e-4 for v in s.views)
        return
    for v, m in zip(s.views, designs()):
        o = CrashSolver(m, **dev)
        o.run()
        close(state(o, 2), state(v, 2), 0. if mode == 'device' else TOL)


@pytest.mark.parametrize('name', ['tie_both', 'f_linear', 'pre_force'])
def test_history_keeps_its_values(name):
    r"""The arrays of ``history`` are copies: they hold the state of their increment, although the compiled joints update theirs in place"""
    s = solver(name, True, 20)
    x = [s.model.blocks[2].history()] + [w.history() for w in s.model.walls]
    old = [{k: np.array(v) for k, v in h.items()} for h in x]
    for _ in range(40):
        s.step()
    assert all(np.array_equal(h[k], o[k], equal_nan=True) for h, o in zip(x, old) for k in h)
    assert not np.array_equal(x[0]['force'], s.model.blocks[2].history()['force'])


def test_pretension_reaches_its_force():
    r"""The connectors with pretension carry the force of the card when the section locks, in the device-time mode"""
    s = solver('pre_force', device_time=True)
    while float(s.t) < 5.5e-5:
        s.step()
    T = s.model.walls[0].T.cpu().numpy()
    assert np.abs(T - [300., 200.]).max() < 30., T


@pytest.mark.parametrize('name', MIXED)
def test_element_bounds(name):
    r"""The largest bounds of the other elements at the nodes of the joints are those of the torch blocks bit for bit"""
    s, c = solver(name, False, 50), solver(name, True, 50)
    if s._joint_sum is not None:                               # with the parts of the other joints: round-off of their own steps
        x, y = s._joint_sum.nodal(s), c._joint_sum.nodal(c)
        assert torch.allclose(x, y, rtol=1e-11, atol=0.)
    s._joint_sum = c._joint_sum = None
    for a, b in zip(s.model.blocks[2:], c.model.blocks[2:]):
        c._dt_last = dict(s._dt_last)
        if isinstance(a, Fasteners):
            x, y, nd = a._lam_elements(s), b._lam_elements(c), a.cn[a.cw > 0]
        elif isinstance(a, CohesiveContact):
            x, y, nd = a._lam_elements(s), b._lam_elements(c), torch.cat([a.rn_s.reshape(-1), a.rn_m.reshape(-1)])
        elif isinstance(a, Spring4):
            x, y, nd = a._lam_nodes(s), b._lam_nodes(c), a._dtconn.reshape(-1)
        else:
            continue
        assert float(x[nd].max()) > 0. and torch.equal(x[nd], y[nd])


def test_why_not():
    r"""A law of the user stays in torch with the reason; the types are switched by ``fuse_model``"""
    class MyLaw(FastenerLaw):
        pass
    m = sheets()
    a, b = m.blocks
    m.blocks = [Fasteners([[6., 3., 2.]], [a.conn, b.conn], MyLaw(5e3, 3e3))] + tie()(a, b) + fast(5e3, 3e3)(a, b) + coh()(a, b)
    rep = []
    assert fuse_model(m, report=rep) == 3 and [r[:2] for r in rep] == [(0, 'Fasteners')] and 'MyLaw' in rep[0][2]
    assert [type(q) for q in m.blocks[1:]] == [fj.FusedTiedType2Rupture, fj.FusedFasteners, fj.FusedCohesiveContact]
    m.blocks = coh()(a, b)
    m.blocks[0].material = type('MySeparation', (BilinearTractionSeparation,), {})(1e3, 30., 30., 3., 4.)
    assert 'MySeparation' in fl.why_not(m.blocks[0])
    m.blocks = [Fasteners([[6., 3., 2.]], [a.conn, b.conn], MyLaw(5e3, 3e3))]
    with pytest.raises(NotImplementedError, match='MyLaw'):
        fl.fuse_lines(m, strict=True)
