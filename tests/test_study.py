r"""Design studies (:mod:`crashproof.study`).

Designs, effects, surfaces, Pareto fronts and crush metrics against closed forms or a direct computation. The driver runs a
plane-stress shell element stretched by prescribed motions, whose force and energy are known: one process, several
processes, a batch, the tasks of an array; restart, changed inputs, designs that fail, are killed or take too long; decks with
placeholders; the command line and its JSON.
"""
import itertools
import json
import os
import subprocess
import sys
import textwrap
import time

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
h5py = pytest.importorskip('h5py')
from crashproof.results.writer import write_json_atomic  # noqa: E402
from crashproof.study import (Study, crush_metrics, fit_surface, full_factorial, latin_hypercube, main_effects,  # noqa: E402
                              pareto_front, read_table)
from crashproof.study.cli import main  # noqa: E402
from crashproof.study.deck import fill, placeholders  # noqa: E402

DATA = os.path.join(ROOT, 'tests', 'data', 'radioss')
E, W, L = 70000., 10., 20.                                  # MPa, mm, mm
BUILDER = '''
import math, os, sys, time
import numpy as np
from crashproof.explicit.agent_output import node_probe
from crashproof.explicit.model import CrashModel, Prescribed
from crashproof.explicit.plane_stress import ElasticPlaneStress
from crashproof.explicit.shell4 import ShellQEPH
from crashproof.study import Case

class Bad:
    def __init__(self, kind):
        self.kind, self.stop = kind, False
    def after_step(self, s):
        if s.inc == 5 and self.kind == 'raise':
            raise RuntimeError('broken design')
        if s.inc == 5 and self.kind == 'exit':
            os._exit(3)
        if self.kind == 'slow':
            time.sleep(0.2)

def build(t, u, bad='', young=70000.):
    X = np.array([[0., 0, 0], [20., 0, 0], [20., 10., 0], [0., 10., 0]])
    if bad == 'build':
        raise ValueError('no such tube')
    m = CrashModel(X0=X, rot=np.ones(4, bool), blocks=[ShellQEPH(np.array([[0, 1, 2, 3]]), t, ElasticPlaneStress(young, 0., 2.7e-9))],
                   T=2e-4, prescribed=[Prescribed(np.array([0, 3]), range(6)), Prescribed(np.array([1, 2]), (1, 2, 3, 4, 5)),
                                       Prescribed(np.array([1, 2]), (0,), 'velocity', u / 2e-4)])
    if bad in ('raise', 'exit', 'slow'):
        m.monitors.append(Bad(bad))
    return Case(m, [node_probe('F', [1, 2], 'RF', comp=0), node_probe('U', [1, 2], 'U', comp=0)], data={'area': 10. * t})

def stress(run, parameters):
    return {'stress': abs(run.history('F')[-1]) / (10. * parameters['t'])}
'''


@pytest.fixture
def builder(tmp_path):
    p = tmp_path / 'strip.py'
    p.write_text(BUILDER)
    return str(p)


def study(tmp_path, builder, designs=None, name='st', **kw):
    kw.setdefault('responses', {'last': {'history': 'F', 'stat': 'final'}, 'sig': {'function': builder + ':stress'}, 'A': {'data': 'area'}})
    kw.setdefault('run', {'hist_every': 1, 'units': ['t', 'mm', 's']})
    kw.setdefault('constants', {})
    return Study(str(tmp_path / name), builder + ':build', {'t': (1., 2.), 'u': (0.01, 0.02)}, designs, crush=dict(force='F', displacement='U'), **kw)


# ---------------------------------------------------------------------------------------------- designs
def test_designs(tmp_path):
    r"""Full factorial: all combinations once, with the ends of the ranges. Latin hypercube: one design in each of the n
    intervals of every parameter, the same designs for the same seed. Tables: CSV and JSON give the same designs."""
    par = {'a': (0., 1.), 'b': {'low': 10., 'high': 20., 'levels': 3}, 'c': {'values': ['x', 'y']}}
    d = full_factorial(par, 2)
    assert [tuple(q.values()) for q in d] == list(itertools.product([0., 1.], [10., 15., 20.], ['x', 'y']))
    n = 17
    q = latin_hypercube({'a': (0., 1.), 'b': (10., 20.)}, n, seed=3)
    for k, lo, w in (('a', 0., 1.), ('b', 10., 10.)):
        assert sorted(int((x[k] - lo) / w * n) for x in q) == list(range(n))
    assert q == latin_hypercube({'a': (0., 1.), 'b': (10., 20.)}, n, seed=3) != latin_hypercube({'a': (0., 1.), 'b': (10., 20.)}, n, seed=4)
    c = [x['c'] for x in latin_hypercube({'a': (0., 1.), 'c': {'values': ['x', 'y']}}, 6)]
    assert sorted(c) == ['x'] * 3 + ['y'] * 3
    (tmp_path / 'd.csv').write_text('# made by hand\nt, n, name\n1.5, 3, a\n2, 4, b\n')
    (tmp_path / 'd.json').write_text('{"t": [1.5, 2], "n": [3, 4], "name": ["a", "b"]}')
    assert read_table(str(tmp_path / 'd.csv')) == read_table(str(tmp_path / 'd.json')) == [dict(t=1.5, n=3, name='a'), dict(t=2, n=4, name='b')]
    (tmp_path / 'e.csv').write_text('t,n\n1.5,\n')
    with pytest.raises(ValueError):
        read_table(str(tmp_path / 'e.csv'))
    with pytest.raises(ValueError):
        full_factorial({'a': (1., 1.)})


# --------------------------------------------------------------------------------------------- analysis
def test_main_effects():
    r"""On a two-level factorial the effect is the difference of the level means (computed here directly); on a random sample of a plane it
    is the slope times the range. Exact apart from round-off."""
    rng = np.random.default_rng(0)
    X = np.array(list(itertools.product([1., 3.], [10., 20.], [0., 5.])))
    y = rng.normal(size=8)
    r = {e['name']: e for e in main_effects(X, y, ['a', 'b', 'c'])['effects']}
    for i, k in enumerate('abc'):
        d = y[X[:, i] == X[:, i].max()].mean() - y[X[:, i] == X[:, i].min()].mean()
        assert r[k]['effect'] == pytest.approx(d, abs=1e-13) and len(r[k]['levels']) == 2
    X = rng.uniform(size=(9, 2))
    r = main_effects(X, 4. + 3. * X[:, 0] - 7. * X[:, 1])
    assert r['r2'] == pytest.approx(1.) and [e['name'] for e in r['effects']] == ['x1', 'x0']
    assert r['effects'][0]['effect'] == pytest.approx(-7. * np.ptp(X[:, 1]))
    with pytest.raises(ValueError):
        main_effects(np.array([[0., 0.], [1., 1.], [2., 2.]]), [1., 2., 3.])


def test_response_surface():
    r"""A quadratic function is recovered with no error, also between the designs. For other data the cross-validated error is that of n
    fits with one design left out, made here one by one. Noise without a trend gives the constant."""
    rng = np.random.default_rng(1)
    X = np.c_[rng.uniform(1., 3., 20), rng.uniform(50., 80., 20)]
    f = lambda X: 5. + 2. * X[:, 0] - 0.1 * X[:, 1] + 0.3 * X[:, 0] * X[:, 1] + X[:, 0] ** 2 - 0.01 * X[:, 1] ** 2
    s = fit_surface(X, f(X), ['t', 'w'])
    Z = np.c_[rng.uniform(1., 3., 5), rng.uniform(50., 80., 5)]
    assert s.order == 'quadratic' and np.allclose(s.predict(Z), f(Z), rtol=1e-11) and s.quality['r2_cv'] == pytest.approx(1.)
    y = f(X) + rng.normal(size=20)
    s = fit_surface(X, y, order='interaction')
    z = (2 * X - X.min(0) - X.max(0)) / np.ptp(X, 0)
    A = np.c_[np.ones(20), z, z[:, 0] * z[:, 1]]
    e = [y[i] - A[i] @ np.linalg.lstsq(np.delete(A, i, 0), np.delete(y, i), rcond=None)[0] for i in range(20)]
    assert s.quality['rmse_cv'] == pytest.approx(np.sqrt(np.mean(np.square(e))), rel=1e-10)
    assert s.predict({'x0': 2., 'x1': 60.}).shape == (1,) and s.inside([[2., 60.], [9., 60.]]).tolist() == [True, False]
    y = np.random.default_rng(5).normal(size=20)
    q = fit_surface(X, y)
    assert q.quality['rmse_cv'] == min(v for v in q.quality['tried'].values()) and q.order == 'constant'
    with pytest.raises(ValueError):
        fit_surface(X[:6], y[:6], order='quadratic')


def test_pareto_front():
    r"""The front equals that of the definition, applied pair by pair."""
    Y = np.round(np.random.default_rng(2).uniform(size=(40, 2)), 1)            # with equal values
    beats = lambda a, b: a[0] <= b[0] and a[1] >= b[1] and (a[0] < b[0] or a[1] > b[1])
    ref = [not any(beats(a, b) for a in Y) for b in Y]
    assert pareto_front(Y, ['min', 'max']).tolist() == ref and 0 < sum(ref) < 40
    assert pareto_front([[1., np.nan], [2., 1.]], ['min', 'min']).tolist() == [False, True]


def test_crush_metrics():
    r"""Closed form for a triangular curve: energy F d / 2, mean force F / 2, efficiency 1 / 2; cut at d_max between two rows. The
    trapezoidal rule is exact for straight lines."""
    d = -np.linspace(0., 8., 21) + 3.
    r = crush_metrics(1000. * (3. - d) / 8., d, mass=2.)
    assert r['absorbed_energy'] == pytest.approx(4000.) and r['mean_force'] == pytest.approx(500.) and r['peak_force'] == 1000.
    assert r['crush_force_efficiency'] == pytest.approx(0.5) and r['specific_energy_absorption'] == pytest.approx(2000.)
    r = crush_metrics(1000. * (3. - d) / 8., d, d_max=5.)
    assert r['absorbed_energy'] == pytest.approx(0.5 * 625. * 5.) and r['peak_force'] == pytest.approx(625.) and 'mass' not in r
    with pytest.raises(ValueError):
        crush_metrics([1., 2.], [0., 1.], d_max=2.)


# ---------------------------------------------------------------------------------------------- driver
def check(row, young=E):
    r"""Force, energy and stress of the stretched element, ``F = E W t u / L``.

    The strain is 0.05 to 0.1 %, so a strain measure of finite deformation differs from u / L by at most 0.1 %; the ends are
    prescribed, so there is no vibration, but the membrane damping of the shell adds a force that is proportional to the
    strain rate: 2 % covers both."""
    F = young * W * row['t'] * row['u'] / L
    assert abs(row['last']) == pytest.approx(F, rel=0.02) and row['peak_force'] == pytest.approx(F, rel=0.02)
    assert row['absorbed_energy'] == pytest.approx(0.5 * F * row['u'], rel=0.04)
    assert row['stress'] == pytest.approx(young * row['u'] / L, rel=0.02)
    assert row['mass'] == pytest.approx(2.7e-9 * W * L * row['t'], rel=1e-12) and row['A'] == 10. * row['t']
    assert row['specific_energy_absorption'] == pytest.approx(row['absorbed_energy'] / row['mass'])


def test_run_tables_restart(tmp_path, builder):
    r"""Four designs in one process: responses near the closed form, tables in JSON and HDF5 equal, units. A second run does
    nothing; other responses are computed without a new run; another constant gives new folders and leaves the old results alone."""
    st = study(tmp_path, builder)
    s = st.run()
    assert s['state'] == 'finished' and s['counts']['finished'] == 4 and not s['response_errors'] and not s['failed']
    rows = st.table()
    for r in rows:
        check(r)
    assert [(r['t'], r['u']) for r in rows] == [(1., .01), (1., .02), (2., .01), (2., .02)]
    with open(st.p('results.json')) as f:
        js = json.load(f)
    assert js['units']['peak_force'] == 'N' and js['rows'][3]['peak_force'] == rows[3]['peak_force']
    with h5py.File(st.p('study.h5'), 'r') as f:
        assert f['results/mean_force'][()].tolist() == [r['mean_force'] for r in rows] and f['designs/t'][()].tolist() == [1., 1., 2., 2.]
        assert f['results/mean_force'].attrs['units'] == 'N' and f['results/state'][0] == b'finished'
    stamp = {d: os.stat(st.p('runs', d, 'history.h5')).st_mtime_ns for d in os.listdir(st.p('runs'))}
    ran = []
    st = Study.load(st.folder)                                              # from study.json alone
    st.run(progress=ran.append)
    assert not ran and [r['mean_force'] for r in st.table()] == [r['mean_force'] for r in rows]
    st = study(tmp_path, builder, responses={'twice': {'history': 'F', 'stat': 'final', 'scale': 2.}})
    st.run(progress=ran.append)
    assert not ran and st.table()[0]['twice'] == 2. * rows[0]['last'] and 'last' not in st.table()[0]
    assert {d: os.stat(st.p('runs', d, 'history.h5')).st_mtime_ns for d in os.listdir(st.p('runs'))} == stamp
    st = study(tmp_path, builder, constants={'young': 35000.})
    assert st.pending() == [0, 1, 2, 3]
    s = st.run(progress=ran.append)
    assert len(ran) == 4 and len(os.listdir(st.p('runs'))) == 8 and 'earlier inputs' in s['warnings'][0]
    check(st.table()[2], 35000.)
    with open(builder, 'a') as f:                                          # a change of the builder counts as well
        f.write('\n# changed\n')
    assert study(tmp_path, builder).pending() == [0, 1, 2, 3]


def test_best_effects_surface_pareto(tmp_path, builder):
    r"""Selection from a run study: the best designs under a constraint, the effect of the parameters on the stress (that of the displacement
    only), a surface of the force (product of both parameters: ``interaction`` is exact), the front of energy and mass."""
    st = study(tmp_path, builder, {'kind': 'factorial', 'levels': 3})
    st.run()
    rows = st.table()
    b = st.best('absorbed_energy', maximize=True, where=['mass <= 8.2e-7', 'stress < 60'], n=2)
    ok = sorted((r for r in rows if r['mass'] <= 8.2e-7 and r['stress'] < 60.), key=lambda r: -r['absorbed_energy'])[:2]
    assert [r['design'] for r in b] == [r['design'] for r in ok] and len(b) == 2
    assert st.best('mass', where=['stress > 1e9']) == []
    with pytest.raises(KeyError):
        st.best('nothing')
    with pytest.raises(ValueError):
        st.best('mass', where=['mass around 3'])
    e = {q['name']: q for q in st.effects('stress')['effects']}
    assert e['u']['effect'] == pytest.approx(E * 0.01 / L, rel=0.02) and abs(e['t']['effect']) < 1e-6 * e['u']['effect']
    s = st.surface('peak_force', 'interaction')
    # damping and finite strain are proportional to t, and in u they are a small curvature: 1e-3 of the force
    assert s.quality['rmse_cv_relative'] < 1e-3 and s.predict({'t': 1.3, 'u': 0.013})[0] == pytest.approx(E * W * 1.3 * 0.013 / L, rel=0.02)
    p = [r['design'] for r in st.pareto({'mass': 'min', 'absorbed_energy': 'max'})]
    assert p == [2, 5, 8]                                                   # the largest displacement of each thickness


def test_failures(tmp_path, builder):
    r"""A design that cannot be built, one that raises in the run and one over its time limit are recorded with their reason; the others
    finish. Failed designs run again on request only. In a batch the result is the same."""
    des = [dict(t=1., u=0.01, bad=b) for b in ('', 'raise', 'build', 'slow')] + [dict(t=2., u=0.02, bad='')]
    for name, batch in (('one', 1), ('batch', 5)):
        st = Study(str(tmp_path / name), builder + ':build', designs=des, crush=dict(force='F', displacement='U'),
                   run={'hist_every': 1, 'time_limit': 4.}) if batch == 1 else \
            Study(str(tmp_path / name), builder + ':build', designs=[d for d in des if d['bad'] != 'slow'],
                  crush=dict(force='F', displacement='U'), run={'hist_every': 1})
        s = st.run(batch=batch)
        rows = st.table()
        assert [r['state'] for r in rows] == ['finished'] + ['failed'] * (len(rows) - 2) + ['finished']
        assert 'broken design' in rows[1]['reason'] and 'no such tube' in rows[2]['reason'] and s['state'] == 'finished'
        assert batch > 1 or 'time limit' in rows[3]['reason']
        assert rows[1]['peak_force'] is None and rows[-1]['peak_force'] > 0. and [f['design'] for f in s['failed']] == list(range(1, len(rows) - 1))
        ran = []
        st.run(progress=ran.append)
        assert not ran
        st.run(retry_failed=True, designs=[1], progress=ran.append)
        assert [r['design'] for r in ran] == [1] and ran[0]['state'] == 'failed'


def test_batch_equals_single(tmp_path, builder):
    r"""The results of a batch are those of single runs. The designs have the same elements and so the same time increment:
    equal to 1e-12 (round-off of the torch blocks)."""
    a, b = study(tmp_path, builder, name='a'), study(tmp_path, builder, name='b')
    a.run()
    b.run(batch=3)
    for p, q in zip(a.table(), b.table()):
        for k in ('peak_force', 'absorbed_energy', 'mass', 'stress'):
            assert q[k] == pytest.approx(p[k], rel=1e-12), k
    with open(os.path.join(b.run_dir(0), 'design.json')) as f:
        assert json.load(f)['batch'] == [0, 1, 2]


@pytest.mark.skipif(not torch.cuda.is_available(), reason='no CUDA')
@pytest.mark.parametrize('mode, used', [('auto', 'device'), ('graph', 'graph')])
def test_batch_modes_on_cuda(tmp_path, builder, mode, used):
    r"""On a GPU the designs of a batch run in the device-time mode without an option, and with graphs on request: one batch, not runs of
    their own"""
    s = study(tmp_path, builder, name=mode, run=dict(compiled=True, hist_every=1, device='cuda', batch_mode=mode))
    s.run(batch=3)
    for i in range(3):
        with open(os.path.join(s.run_dir(i), 'design.json')) as f:
            rec = json.load(f)
        assert rec['state'] == 'finished' and rec['batch'] == [0, 1, 2] and rec['batch_mode'] == used and 'note' not in rec


def test_batch_with_graphs_is_not_split(tmp_path, builder, monkeypatch):
    r"""``batch_mode='graph'`` gives the designs to one ``BatchSolver`` with graphs (solved here without them, on the CPU)"""
    from crashproof.explicit import batch_models
    seen, new = [], batch_models.BatchSolver

    def solver(models, device='cpu', cuda_graph=False, **kw):
        seen.append((len(models), device, cuda_graph, kw['device_time']))
        return new(models, device='cpu', **kw)
    monkeypatch.setattr(batch_models, 'BatchSolver', solver)
    s = study(tmp_path, builder, run=dict(compiled=True, batch_mode='graph', device='cuda'))
    s.run_batch([0, 1, 2])
    assert seen == [(3, 'cuda', True, True)]


def test_batch_in_device_time_mode(tmp_path, builder):
    r"""``batch_mode='device'``: the compiled designs of a batch have their own increments, so the results are those of the single runs to
    round-off (1e-9), and the hash of a design is the same. Designs whose blocks are not compiled are solved by a batch in the default
    mode, with the reason in ``design.json``."""
    a = study(tmp_path, builder, name='a', run=dict(compiled=True, hist_every=1))
    b = study(tmp_path, builder, name='b', run=dict(compiled=True, hist_every=1, batch_mode='device'))
    c = study(tmp_path, builder, name='c', run=dict(hist_every=1, batch_mode='device'))
    a.run()
    b.run(batch=3)
    c.run(batch=3)
    assert [a.design_hash(i) for i in range(3)] == [b.design_hash(i) for i in range(3)]
    for p, q in zip(a.table(), b.table()):
        assert q['state'] == 'finished'
        for k in ('peak_force', 'absorbed_energy', 'mass', 'stress'):
            assert q[k] == pytest.approx(p[k], rel=1e-9), k
    rec = []
    for s in (b, c):
        with open(os.path.join(s.run_dir(0), 'design.json')) as f:
            rec.append(json.load(f))
    assert rec[0]['batch_mode'] == 'device' and 'note' not in rec[0]
    assert rec[1]['batch_mode'] == 'default' and rec[1]['batch'] == [0, 1, 2] and 'is not compiled' in rec[1]['note']
    with pytest.raises(ValueError, match='batch_mode'):
        study(tmp_path, builder, name='d', run=dict(batch_mode='gpu'))
    with pytest.raises(ValueError, match='cuda'):
        study(tmp_path, builder, name='d', run=dict(batch_mode='graph'))


def test_killed_design_runs_again(tmp_path, builder):
    r"""A design whose process has gone (here: a record with the number of a process that does not exist) counts as killed
    and is run by the next call."""
    st = study(tmp_path, builder)
    st.run(designs=[0, 1])
    f = os.path.join(st.run_dir(1), 'design.json')
    with open(f) as g:
        rec = json.load(g)
    p = subprocess.Popen(['true'])
    p.wait()
    write_json_atomic(f, dict(rec, state='running', pid=p.pid))
    s = st.status()
    assert s['state'] == 'incomplete' and s['counts']['killed'] == 1 and st.pending() == [1, 2, 3]
    assert st.run()['counts']['finished'] == 4


def test_processes(tmp_path, builder):
    r"""Two worker processes give the results of one process bit for bit; a design that ends its process has failed, and the other
    designs are still run."""
    a = study(tmp_path, builder, name='a')
    a.run()
    b = study(tmp_path, builder, name='b')
    s = b.run(processes=2, threads=1)
    assert s['counts']['finished'] == 4
    assert [r['mean_force'] for r in a.table()] == [r['mean_force'] for r in b.table()]
    pid = set()
    for i in range(4):
        with open(os.path.join(b.run_dir(i), 'design.json')) as f:
            pid.add(json.load(f)['pid'])
    assert os.getpid() not in pid
    c = Study(str(tmp_path / 'c'), builder + ':build', designs=[dict(t=1., u=0.01, bad=x) for x in ('exit', '')], run={'hist_every': 1})
    s = c.run(processes=2)
    assert [r['state'] for r in c.table()] == ['failed', 'finished'] and 'exit code 3' in c.table()[0]['reason']
    with open(c.p('study.json')) as f:
        d = json.load(f)
    c.save = lambda: write_json_atomic(c.p('study.json'), dict(d, definition=dict(d['definition'], builder='gone.py:build', run={'x': 1})))
    with pytest.raises(RuntimeError, match='could not start'):            # no design is blamed for it
        c.run(processes=2, retry_failed=True)
    with pytest.raises(ValueError):                                       # no other process can find this builder
        Study(str(tmp_path / 'd'), lambda t: None, {'t': (1., 2.)}).run(processes=2)


# ----------------------------------------------------------------------------------------------- decks
def test_deck_fields():
    r"""Placeholders of a fixed-width deck keep the columns; numbers keep all digits that fit; comments are left alone."""
    t = '#   {x}\n         1{x                 }{n     }\n'
    assert placeholders(t, True) == {'x', 'n'}
    q = fill(t, dict(x=1. / 3., n=12), True)
    assert q == '#   {x}\n         1' + repr(1. / 3.).rjust(20) + '12'.rjust(8) + '\n'
    assert fill('{x:.3f}, {y}\n', dict(x=2., y=0.1)) == '2.000, 0.1\n'
    with pytest.raises(ValueError):
        fill('{x}', dict(x=123456), True)
    with pytest.raises(KeyError):
        fill('{y}', dict(x=1.))


def test_radioss_deck_study(tmp_path):
    r"""Study of an OpenRadioss deck (one thick shell stretched to yield): Young's modulus and yield stress as placeholders. A design with the
    values of the deck gives the results of the deck itself bit for bit; parameters without a placeholder are refused."""
    from crashproof.explicit.agent_output import AgentOutput, node_probe
    from crashproof.explicit.from_radioss import model_from_radioss, solver_from_radioss
    with open(os.path.join(DATA, 'AL_MEMBRANE_0000.rad')) as f:
        text = f.read()
    new = text.replace('                  70 ', '{E                 } ').replace('               0.337', '{A                 }')
    assert new.count('{') == 2 and len(new) == len(text)
    (tmp_path / 'M_0000.rad').write_text(new)
    with open(os.path.join(DATA, 'AL_MEMBRANE_0001.rad')) as f:
        (tmp_path / 'M_0001.rad').write_text(f.read().replace('                 0.1', '                0.02'))
    st = Study(str(tmp_path / 's'), deck=str(tmp_path / 'M_0000.rad'), parameters={'E': (50., 70.), 'A': (0.2, 0.337)},
               designs=[dict(E=70., A=0.337), dict(E=50., A=0.2)], responses={'F': {'history': 'F', 'stat': 'final'}},
               run={'hist_every': 5, 'probes': [dict(name='F', nodes=[2, 4, 6, 8], what='RF', comp=0)]})
    s = st.run()
    assert s['counts']['finished'] == 2, s
    (tmp_path / 'ref_0000.rad').write_text(text)
    (tmp_path / 'ref_0001.rad').write_text((tmp_path / 'M_0001.rad').read_text())
    m = model_from_radioss(str(tmp_path / 'ref_0000.rad'))
    r = AgentOutput(solver_from_radioss(m), str(tmp_path / 'ref'), hist_every=5, probes=[node_probe('F', [1, 3, 5, 7], 'RF', comp=0)])
    r.run()
    from crashproof.results import open_run
    F = [q['F'] for q in st.table()]
    assert F[0] == open_run(str(tmp_path / 'ref')).history('F')[-1] and abs(F[1]) < 0.8 * abs(F[0])
    bad = Study(str(tmp_path / 'b'), deck=str(tmp_path / 'M_0000.rad'), parameters={'E': (50., 70.), 'A': (0.2, 0.3), 'q': (0., 1.)})
    bad.run(designs=[0])
    assert 'without a placeholder' in bad.table()[0]['reason']


def test_abaqus_deck_study(tmp_path):
    r"""Study of an Abaqus deck: a C3D8R element under uniaxial strain (all other motions held). The stress is
    ``(lambda + 2 mu) eps``: force to 1 % at a strain of 0.1 % (bulk viscosity and finite strain)."""
    (tmp_path / 'cube.inp').write_text(textwrap.dedent('''\
        *Heading
        ** a comment with {braces}
        *Node, nset=ALL
        1, 0., 0., 0.
        2, 1., 0., 0.
        3, 1., 1., 0.
        4, 0., 1., 0.
        5, 0., 0., 1.
        6, 1., 0., 1.
        7, 1., 1., 1.
        8, 0., 1., 1.
        *Element, type=C3D8R, elset=E
        1, 1, 2, 3, 4, 5, 6, 7, 8
        *Nset, nset=BOT
        1, 2, 3, 4
        *Nset, nset=TOP
        5, 6, 7, 8
        *Solid Section, elset=E, material=MAT
        ,
        *Material, name=MAT
        *Density
        7.8e-9,
        *Elastic
        {young}, 0.3
        *Amplitude, name=RAMP, definition=SMOOTH STEP
        0., 0., 2e-5, 1.
        *Step, name=load, nlgeom=YES
        *Dynamic, Explicit
        , 2e-5
        *Boundary, amplitude=RAMP
        BOT, 1, 3, 0.
        TOP, 1, 2, 0.
        TOP, 3, 3, {u}
        *End Step
        '''))
    st = Study(str(tmp_path / 's'), deck=str(tmp_path / 'cube.inp'), parameters={'young': (1e5, 2e5)}, constants={'u': 1e-3},
               responses={'F': {'history': 'F', 'stat': 'final'}},
               run={'hist_every': 1, 'probes': [dict(name='F', nset='TOP', what='RF', comp=2)]})
    s = st.run()
    assert s['counts']['finished'] == 2, s
    for r in st.table():
        M = r['young'] * 0.7 / (1.3 * 0.4)
        assert r['F'] == pytest.approx(M * 1e-3, rel=0.01)


# --------------------------------------------------------------------------------------------- execution
def test_job_scripts_and_tasks(tmp_path, builder):
    r"""The scripts of the three schedulers are valid shell scripts with the options asked for and are not submitted; the tasks of an
    array together run every design once."""
    st = study(tmp_path, builder)
    from crashproof.study.execute import work, write_job
    for kind, words in (('pbs', ['#PBS -t 1-2', 'ppn=3', '$((PBS_ARRAYID - 1))', '#PBS -q short']),
                        ('pbspro', ['#PBS -J 1-2', 'ncpus=3', 'PBS_ARRAY_INDEX']),
                        ('slurm', ['#SBATCH --array=1-2', '--cpus-per-task=3', 'SLURM_ARRAY_TASK_ID', '#SBATCH -q short'])):
        p = write_job(st, kind, tasks=2, threads=3, walltime='00:10:00', options=['-q short'], setup=['export FEX_BUILD_DIR=/tmp/x'])
        with open(p) as f:
            text = f.read()
        assert all(w in text for w in words + ['OMP_NUM_THREADS=3', 'export FEX_BUILD_DIR=/tmp/x', '00:10:00']), text
        assert subprocess.run(['bash', '-n', p]).returncode == 0
    s = work(st, 1, 2)
    assert s['counts']['finished'] == 2 and st.pending() == [0, 2] and s['state'] == 'incomplete'
    assert work(st, 0, 2)['state'] == 'finished'


def test_cli(tmp_path, builder, capsys):
    r"""Command line on a JSON file: run, status, table, best, effects, surface, pareto, script; one JSON object with ``--json``;
    exit codes 0, 1 (no design fulfils the constraints, a design has failed) and 2 (error in the input)."""
    f = tmp_path / 'case.json'
    f.write_text(json.dumps(dict(builder='strip.py:build', parameters={'t': {'low': 1., 'high': 2., 'unit': 'mm'}, 'u': [0.01, 0.02]},
                                 designs={'kind': 'lhs', 'n': 5, 'seed': 2}, crush=dict(force='F', displacement='U'),
                                 run=dict(hist_every=1, units=['t', 'mm', 's']))))

    def cli(*a, code=0):
        capsys.readouterr()
        assert main(list(a)) == code
        out = capsys.readouterr().out
        return json.loads(out) if '--json' in a else out
    assert cli('run', str(f), '--json')['counts']['finished'] == 5
    folder = str(tmp_path / 'case_study')
    assert 'FINISHED' in cli('status', folder)
    rows = cli('table', folder, '--json')['rows']
    assert len(rows) == 5 and rows[0]['peak_force'] > 0. and 'peak_force [N]' in cli('table', folder)
    top = cli('best', folder, '--by', 'peak_force', '--max', '-n', '1', '--json')['rows']
    assert [r['design'] for r in top] == [max(rows, key=lambda r: r['peak_force'])['design']]
    assert 'no designs' in cli('best', folder, '--by', 'mass', '--where', 'mass < 0', code=1)
    assert cli('effects', folder, '--response', 'peak_force', '--json')['n'] == 5 and 'r2' in cli('effects', folder, '--response', 'mass')
    p = cli('surface', folder, '--response', 'mass', '--order', 'linear', '--at', 't=1.5,u=0.015', '--json')
    assert p['predictions'][0]['value'] == pytest.approx(2.7e-9 * W * L * 1.5, rel=1e-10)
    assert 'left out' in cli('surface', folder, '--response', 'mass')
    assert cli('pareto', folder, '--min', 'mass', '--max', 'absorbed_energy', '--json')['rows']
    assert 'sbatch' in cli('script', folder, '--scheduler', 'slurm')
    assert 'error' in cli('best', folder, '--by', 'nothing', '--json', code=2)
    assert cli('table', str(tmp_path / 'none.json'), '--json', code=2)['error']
    d = json.loads(f.read_text())
    f.write_text(json.dumps(dict(d, designs=[dict(t=1., u=0.01)], constants={'bad': 'raise'}, folder='other')))
    assert cli('run', str(f), '--json', code=1)['failed'][0]['design'] == 0


def test_definition_errors(tmp_path, builder):
    r"""Errors in the definition are found before anything runs."""
    par = {'t': (1., 2.)}
    for kw in (dict(), dict(builder=builder + ':build', deck='x.inp'), dict(builder=builder + ':build', run={'threads': 3}),
               dict(builder=builder + ':build', constants={'t': 1.}), dict(builder=builder + ':build', designs=[{'q': 1.}]),
               dict(builder=builder + ':build', responses={'t': {'data': 'mass'}})):
        with pytest.raises(ValueError):
            Study(str(tmp_path / 'x'), parameters=par, **kw)
    st = Study(str(tmp_path / 'y'), builder + ':build', {'t': (1., 2.)}, constants={'u': 0.01}, run={'hist_every': 1},
               responses={'a': {'history': 'nothing'}, 'b': {'data': 'mass'}})
    t0 = time.time()
    s = st.run(designs=[0])
    assert [e['response'] for e in s['response_errors']] == ['a'] and st.table()[0]['b'] > 0. and time.time() - t0 < 60.
