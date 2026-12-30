r"""Batches of general models (:mod:`crashproof.explicit.batch_models`) on the CPU.

The reference of every design is its own run by :class:`CrashSolver` with the time increments of the batch
(``verif/crash/batch/check_batch.py``, which has many more cases). Tested here: a few cases with shells, solids, rigid
bodies, walls, ties and contact; a design that fails in three ways next to two sound ones; stop criteria; run folders;
the models that are refused.
"""
import copy
import math
import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'verif', 'crash', 'batch'))
import check_batch as cb  # noqa: E402
from crashproof.explicit.agent_output import node_probe  # noqa: E402
from crashproof.explicit.batch_models import BatchSolver, batch_models, why_not  # noqa: E402
from crashproof.explicit.model import Amplitude, CrashModel, Load, Prescribed  # noqa: E402
from crashproof.explicit.plane_stress import J2JohnsonCookPlaneStress, JohnsonCookHardening  # noqa: E402
from crashproof.explicit.shell4 import ShellQEPH  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402
from crashproof.results import open_run  # noqa: E402

FIELDS = ('u', 'v', 'a', 'w', 'rf', 'fint')


@pytest.mark.parametrize('case', ['mixed/fused', 'shells/fused', 'hooks/fused', 'ties/fused', 'contact25/all'])
def test_equals_own_runs_compiled(case):
    r"""With compiled blocks every array of every design is that of its own run, bit for bit; the energies agree to 1e-13.

    An element of a compiled block gets the same operations at any position of the block, so nothing may differ. The energies
    of the batch are sums in another order: some 1e3 terms with a rounding of 1e-16 each."""
    s, res = cb.run(case)
    assert s.model.joined >= 1
    for a, b in res:
        assert a.keys() == b.keys()
        for k in a:
            if k.startswith('E'):
                assert np.allclose(a[k], b[k], rtol=1e-13, atol=1e-13 * np.abs(b[k]).max()), k
            else:
                assert np.array_equal(a[k], b[k], equal_nan=True), k
    assert not np.allclose(res[0][0]['n:u'], res[1][0]['n:u'])          # the designs are different


def test_equals_own_runs_torch():
    r"""With torch blocks the designs agree with their own runs to 1e-10.

    The vectorised kernels of torch round an element by its position in the block; in 300 increments with yielding shells and
    solids the 1e-16 grow to 7e-14 here."""
    _, res = cb.run('mixed/torch')
    for a, b in res:
        for k, x in cb.cd.compare(a, b)[2].items():
            assert x < 1e-10, k


# ------------------------------------------------------------------------------------------------
def strip(t=1., F=20., n=8, T=2e-4, size=5.):
    r"""Cantilever strip of ``2 n`` elastic-plastic shells under a tip force (mm, t, s)"""
    x, y = np.meshgrid(np.arange(n + 1) * size, np.arange(3) * size, indexing='ij')
    X = np.stack([x.ravel(), y.ravel(), 0. * x.ravel()], 1)
    i = (np.arange(n)[:, None] * 3 + np.arange(2)[None]).ravel()
    mat = J2JohnsonCookPlaneStress(70000., 0.3, 2.7e-9, JohnsonCookHardening(200., 300., 0.5))
    return CrashModel(X0=X, rot=np.ones(len(X), bool), blocks=[ShellQEPH(np.stack([i, i + 3, i + 4, i + 1], 1), t, mat)], T=T,
                      prescribed=[Prescribed(np.arange(3), range(6))],
                      loads=[Load(np.arange(3 * n, 3 * n + 3), 2, F, Amplitude('smooth', T=0.5 * T))])


def own(view, model):
    r"""Own run of ``model`` with the increments that the design ``view`` has taken"""
    o = CrashSolver(model, device_time=False)
    for dt in view.batch.dts[:view.inc]:
        o.step(dt)
    return o


class Batch(BatchSolver):
    r"""Batch that keeps its increments"""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.dts = []

    def step(self, dt=None):
        super().step(dt)
        self.dts.append(self.dt_prev)


def same(view, o):
    r"""Fields to 1e-10 of their largest value (round-off of the torch blocks grows from 1e-16 in some 300 increments)"""
    for k in FIELDS:
        a, b = getattr(view, k), getattr(o, k)
        assert torch.isfinite(a).all() and (a - b).abs().max() <= 1e-10 * b.abs().max() + 1e-30, k
    for k in o.E:
        assert abs(view.E[k] - o.E[k]) <= 1e-10 * max(abs(o.E['ALLIE']), abs(o.E['ALLKE'])), k


class NaNLoad:
    r"""Load that is not a number after a time"""

    def add_fext(self, s, t):
        if t > 1e-4:
            s.fext[-1, 2] += math.nan


class Raises:
    r"""Load or monitor that raises after a time"""

    def add_fext(self, s, t):
        if t > 1e-4:
            raise RuntimeError('capacity of the design exceeded')

    def after_step(self, s):
        self.add_fext(s, s.t)


@pytest.mark.parametrize('kind', ['nan', 'raises', 'monitor', 'inf_velocity'])
def test_failed_design_leaves_the_others(kind):
    r"""A design that fails half way (force that is not a number, an exception in a load or in a monitor, an infinite velocity) ends with its reason; the other
    two reach the end time and equal their own runs."""
    ms = [strip(1.), strip(1.2), strip(1.4, 30.)]
    if kind == 'monitor':
        ms[1].monitors.append(Raises())
    elif kind != 'inf_velocity':
        ms[1].loads.append(NaNLoad() if kind == 'nan' else Raises())
    s = Batch(ms)
    if kind == 'inf_velocity':
        while s.t < 1e-4:
            s.step()
        s.views[1].v[-1, 2] = math.inf
    s.run()
    a, b, c = s.views
    assert (a.state, b.state, c.state) == ('finished', 'failed', 'finished')
    assert 1e-4 <= b.t < 1.1e-4 and a.t == c.t == pytest.approx(2e-4) and b.reason and b.error is not None
    if kind in ('raises', 'monitor'):
        assert 'capacity of the design exceeded' in b.reason
    same(a, own(a, strip(1.)))
    same(c, own(c, strip(1.4, 30.)))
    assert all(math.isfinite(e) for e in s.E.values())


class StopAt:
    r"""Monitor that stops when the tip has moved by ``u``"""

    def __init__(self, u):
        self.u, self.stop, self.reason = u, False, 'tip displacement reached'

    def after_step(self, s):
        self.stop = float(s.u[-1, 2]) > self.u


def test_stop_of_one_design():
    r"""A design stopped by its monitor keeps the state of that increment, which is that of its own run; the other goes on
    and still equals its own run."""
    ms = [strip(1.), strip(1.4, 30.)]
    ms[0].monitors.append(StopAt(0.05))
    s = Batch(ms)
    s.run()
    a, b = s.views
    assert a.state == 'stopped' and a.reason == 'tip displacement reached' and a.t < b.t and b.state == 'finished'
    assert float(a.u[-1, 2]) > 0.05
    same(a, own(a, strip(1.)))
    same(b, own(b, strip(1.4, 30.)))
    assert ms[0].blocks[0].eint.sum() == pytest.approx(a.E['ALLIE'], rel=1e-12)       # its block keeps its state too


def test_common_time_increment():
    r"""The increment is the smallest of the designs: that of the finest mesh, a fifth of the element size of the other, gives five
    times smaller steps than the coarse design needs (elements stay near their initial shape: 2 %)."""
    s = Batch([strip(size=5.), strip(size=1., F=1.)])
    s.step()
    a, b = s.views
    assert a.dt_own / b.dt_own == pytest.approx(5., rel=0.02)
    assert s.dt == b.dt_own and b.n_governed >= 1 and a.n_governed == 0
    own_dt = CrashSolver(strip(size=5.), device_time=False).dt
    assert a._dt0 == pytest.approx(own_dt, rel=1e-14)


def test_dt_stop():
    r"""With ``dt_stop`` a design whose own increment falls ends as ``stopped``; the others go on."""
    s = Batch([strip(), strip()], dt_stop=0.5)
    part = s.views[1].model.blocks[0]
    for _ in range(3):
        s.step()
    x = s.X0.clone()
    s.u[s.views[1].nodes, 0] = -0.7 * x[s.views[1].nodes, 0]            # elements squeezed to 30 %
    s.run()
    assert s.views[1].state == 'stopped' and 'time increment' in s.views[1].reason and s.views[0].state == 'finished'
    assert part.ne == 16
    same(s.views[0], own(s.views[0], strip()))


def test_run_folders(tmp_path):
    r"""Each design has its run folder, as a run alone: state, histories of the probes (nodes of the design) equal to the solver at
    the end, and the failure files of the one that fails."""
    pytest.importorskip('h5py')
    ms = [strip(1.), strip(1.2), strip(1.4, 30.)]
    ms[1].loads.append(Raises())
    s = BatchSolver(ms, names=['a', 'b', 'c'])
    for k in range(3):
        s.output(k, str(tmp_path / str(k)), hist_dt=2e-5, units=('t', 'mm', 's'), probes=[node_probe('tip', [26], 'U', comp=2)])
    q = s.run_outputs()
    assert [x['state'] for x in q] == ['finished', 'failed', 'finished']
    assert os.path.exists(tmp_path / '1' / 'error.json') and not os.path.exists(tmp_path / '0' / 'error.json')
    for k in (0, 2):
        r = open_run(str(tmp_path / str(k)))
        h = r.history('tip')
        assert len(h) >= 10 and h[-1] == float(s.views[k].u[26, 2]) != 0.
        assert r.summary['energies']['ALLIE'] == s.views[k].E['ALLIE'] if 'energies' in r.summary else True
    assert open_run(str(tmp_path / '0')).history('tip')[-1] != open_run(str(tmp_path / '2')).history('tip')[-1]


def test_refused():
    r"""Models that cannot be in one batch are refused with the reason: different end times, selective mass scaling, shared
    objects; a model that a solver has used."""
    a, b = strip(), strip(T=1e-4)
    assert 'T differs' in why_not([a, b])[0]
    with pytest.raises(NotImplementedError, match='T differs'):
        batch_models([a, b])
    m = strip()
    m.ams = object()
    with pytest.raises(NotImplementedError, match='mass scaling'):
        batch_models([strip(), m])
    m, n = strip(), strip()
    n.loads.append(NaNLoad())
    m.blocks[0].extra = q = StopAt(1.)
    q.__class__.__module__ = 'crashproof.test'
    n.blocks[0].extra = q
    with pytest.raises(NotImplementedError, match='shares'):
        batch_models([m, n])
    m = strip()
    CrashSolver(m)
    with pytest.raises(NotImplementedError, match='already set up'):
        batch_models([m, strip()])
    for case in cb.REFUSED:
        with pytest.raises(NotImplementedError):
            cb.run(case, n=1)


def test_different_materials_are_not_joined():
    r"""Blocks with other material values are evaluated per design, with the same result."""
    m = strip()
    m.blocks[0].material = J2JohnsonCookPlaneStress(210000., 0.3, 7.8e-9, JohnsonCookHardening(400., 300., 0.5))
    s = Batch([strip(), m])
    assert s.model.joined == 0 and len(s.model.blocks) == 2
    s.run()
    same(s.views[0], own(s.views[0], strip()))


# ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize('name', ['t_jc', 'b_pl', 'b_b31', 'b_sec_b31', 'f_t18', 'f_sec_b31', 's13_pl'])
def test_compiled_line_blocks(name):
    r"""Compiled trusses, beams and springs run per design in a batch: every state is bitwise that of the own run"""
    import test_fused_line as tl
    from crashproof.explicit.fused_shell import fuse_model

    def make(k):
        m = copy.deepcopy(tl.model(name))                 # the designs of a batch share no objects
        m.v0 = m.v0 * (1. - 0.2 * k)
        assert fuse_model(m, strict=True) == 1
        return m
    s = Batch([make(0), make(1)])
    for _ in range(60):
        s.step()
    for k, v in enumerate(s.views):
        a, b = tl.state(v), tl.state(own(v, make(k)))
        assert all(torch.equal(a[q], b[q]) for q in a if q != 'E'), [q for q in a if not torch.equal(a[q], b[q])]
        assert a.keys() == b.keys()
    assert not torch.allclose(s.views[0].u, s.views[1].u)


@pytest.mark.parametrize('kw', [{}, dict(device_time=True)], ids=['host', 'device_time'])
def test_interlaminar_shear_per_design(kw):
    r"""Laminates of two layups and thicknesses in one batch, with a rule for the transverse shear: envelope of each design equal to that
    of its own run with the same increments (1e-8)"""
    from crashproof.explicit.composite import LayeredSection, OrthotropicPlaneStress, Ply
    from crashproof.explicit.failure_index import Rule, StrengthAssessment
    from crashproof.explicit.fused_shell import fuse_model

    def make(k):
        m = strip((1., 1.4)[k], (20., 45.)[k])
        ort = OrthotropicPlaneStress(135e3, 9e3, 0.3, 5e3, 1.6e-9, G13=5e3, G23=3e3)
        t = (1., 1.4)[k]
        c = m.blocks[0].c if hasattr(m.blocks[0], 'c') else m.blocks[0].conn
        m.blocks = [ShellQEPH(np.asarray(c), t, LayeredSection([Ply(t / 4, a, ort) for a in ((0., 90., 90., 0.), (0., 45., -45., 90.))[k]]))]
        assert fuse_model(m, strict=True) == 1
        return m
    s = (Batch if not kw else BatchSolver)([make(0), make(1)], **kw)
    a = []
    for v in s.views:
        a.append(StrengthAssessment(Rule('interlaminar', dict(S13=60., S23=35.)), every=1000))
        a[-1].setup(v)
    for _ in range(60):
        s.step()
    for k, v in enumerate(s.views):
        a[k].evaluate()
        if kw:                                                 # own increments of the design: its own run takes the same
            o = CrashSolver(make(k), device_time=True)
            for _ in range(60):
                o.step()
        else:
            o = own(v, make(k))
        b = StrengthAssessment(Rule('interlaminar', dict(S13=60., S23=35.)), every=1000)
        b.setup(o)
        b.evaluate()
        x, y = a[k].envelope(0), b.envelope(0)
        assert np.allclose(x['rf'], y['rf'], rtol=1e-8) and (x['interface'] == y['interface']).all() and x['rf'].min() < 1e3


def test_design_checks_per_design(tmp_path):
    r"""Strength and quasi-static assessment in the run folder of each design equal those of its own run, with the period
    computed beforehand; natural frequencies are refused for a design in a batch and leave it unchanged"""
    from crashproof.explicit.agent_output import AgentOutput
    from crashproof.explicit.failure_index import StrengthAssessment
    from crashproof.explicit.modes import lowest_modes
    from crashproof.explicit.quasi_static import QuasiStatic
    T1 = [lowest_modes(CrashSolver(m), 1).period[0] for m in (strip(1.), strip(1.4, 30.))]
    kw = lambda k: dict(hist_every=10, arrays=False, strength=StrengthAssessment(every=10, required_rf=1.5),
                        quasi_static=QuasiStatic(period=T1[k]))
    s = Batch([strip(1.), strip(1.4, 30.)])
    for k in range(2):
        s.output(k, str(tmp_path / ('b%d' % k)), **kw(k))
    out = s.run_outputs()
    for k, m in enumerate((strip(1.), strip(1.4, 30.))):
        o = CrashSolver(m, device_time=False)
        a = AgentOutput(o, str(tmp_path / ('o%d' % k)), handle_signals=False, **kw(k))
        a.start()
        for dt in s.dts:
            o.step(dt)
        r = a.close()
        x, y = out[k]['strength'], r['strength']
        assert x['min_rf'] == pytest.approx(y['min_rf'], rel=1e-8) and x['parts'][0]['element'] == y['parts'][0]['element']
        assert x['evaluations'] == y['evaluations'] > 5
        x, y = out[k]['quasi_static'], r['quasi_static']
        assert x['verdict'] == y['verdict'] and x['failed'] == y['failed']
        for c, d in zip(x['criteria'], y['criteria']):
            assert c['name'] == d['name'] and (c['value'] == d['value'] or c['value'] == pytest.approx(d['value'], rel=1e-6)), c
    t = Batch([strip(1., T=2e-5), strip(1.4, T=2e-5)])           # the period by default: a note instead
    t.output(0, str(tmp_path / 'c'), hist_every=5, arrays=False, quasi_static=True)
    q = t.run_outputs()[0]['quasi_static']
    assert q['period'] is None and any('batch' in x for x in q['notes'])
    t = Batch([strip(1.), strip(1.4)])
    ref = Batch([strip(1.), strip(1.4)])
    for _ in range(20):
        t.step(), ref.step()
    with pytest.raises(NotImplementedError, match='batch'):
        lowest_modes(t.views[0], 2)
    for _ in range(20):
        t.step(), ref.step()
    assert torch.equal(t.u, ref.u) and torch.equal(t.v, ref.v)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='no CUDA')
def test_default_mode_of_designs_that_are_not_compiled():
    r"""On CUDA without an option: designs that the device-time mode does not support keep the time increment on the host"""
    assert why_not([strip(), strip()], device_time=True)
    s = BatchSolver([strip(), strip()], device='cuda')
    assert not s.device_time


def test_sandwich_with_a_factor_of_the_time_step():
    r"""Two designs of a thick sandwich, whose shells carry a factor of the time step: it is seen from the part of a design, also after its end"""
    from crashproof.explicit.composite import LayeredSection, OrthotropicPlaneStress, Ply

    def make(k):
        m = strip(6., (20., 45.)[k])
        face, core = (OrthotropicPlaneStress(e, e, 0.3, e / 2.6, rho, G13=e / 2.6, G23=e / 2.6) for e, rho in ((70e3, 2.7e-9), (100., 1e-10)))
        m.blocks = [ShellQEPH(np.asarray(m.blocks[0].conn), 6., LayeredSection([Ply(0.5, 0., face), Ply(5., 0., core), Ply(0.5, 0., face)]))]
        return m
    s = Batch([make(0), make(1)])
    assert s.model.joined == 1
    s.run()
    for k, v in enumerate(s.views):
        f = CrashSolver(make(k)).model.blocks[0]._dt_f
        assert float(f.min()) < 1. and torch.equal(v.model.blocks[0]._dt_f, f)
        same(v, own(v, make(k)))
