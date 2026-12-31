r"""A run whose energies are not finite stops at the next output with an error, writes what it has and keeps the last good restart file
(:mod:`crashproof.explicit.finite`): torch, compiled, device-time mode, batch and two processes"""
import json
import math
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
from test_batch_models import strip  # noqa: E402
from crashproof.explicit import distributed as D  # noqa: E402
from crashproof.explicit.agent_output import AgentOutput  # noqa: E402
from crashproof.explicit.batch_models import BatchSolver  # noqa: E402
from crashproof.explicit.finite import NotFiniteError  # noqa: E402
from crashproof.explicit.fused_shell import fuse_model  # noqa: E402
from crashproof.explicit.model import Amplitude  # noqa: E402
from crashproof.explicit.restart import RestartWriter, load_restart, rank_path, save_restart  # noqa: E402
from crashproof.explicit.sensors import Controls, StopCriteria  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402
from crashproof.results import open_run  # noqa: E402

MODES = ['torch', 'compiled', 'device'] + (['cuda'] if torch.cuda.is_available() else [])
T = 2e-4


def model(mode='torch', bad=True, t=1.):
    r"""The strip of ``test_batch_models.py``; its load is finite and grows beyond all numbers from half of the step on"""
    m = strip(t)
    if bad:
        m.loads[0].amplitude = Amplitude('table', t=[0., 0.5 * T, 0.5 * T, T], f=[1., 1., 1e305, 1e305])
    if mode != 'torch':
        assert fuse_model(m) == 1
    return m


def solver(mode, bad=True):
    kw = dict(device_time=True) if mode in ('device', 'cuda') else dict(device_time=False)
    return CrashSolver(model(mode, bad), device='cuda' if mode == 'cuda' else 'cpu', **kw)


def check_folder(path, dt, late=1):
    r"""State and error of a run folder; the rows up to the failure are there and finite, except the last one"""
    r = open_run(path)
    e = json.load(open(os.path.join(path, 'error.json')))
    assert r.summary['state'] == 'failed' and 'not finite at t = ' in e['message'] and '(increment ' in e['message']
    t, ke = r.history('time'), r.history('ALLKE')
    assert np.isfinite(ke[:-1]).all() and not np.isfinite([r.history(k)[-1] for k in ('ALLKE', 'ALLIE', 'ALLWK')]).all()
    assert len(t) > 5 and 0.5 * T <= t[-1] < 0.5 * T + (1 + late) * dt
    return r


@pytest.mark.parametrize('mode', MODES)
def test_history(mode, tmp_path):
    r"""The error comes with the first history row after the energies are lost, names time and increment, and the folder has the rows"""
    s = solver(mode)
    out = AgentOutput(s, str(tmp_path / 'r'), hist_dt=T / 20, handle_signals=False, device_check_every=2)
    with pytest.raises(NotFiniteError, match=r'energies not finite at t = .* \(increment %s\)' % r'\d+'):
        out.run()
    assert s.t < 0.7 * T
    check_folder(str(tmp_path / 'r'), T / 20)
    assert out not in s.model.monitors


@pytest.mark.parametrize('mode', MODES)
def test_restart_file_stays(mode, tmp_path):
    r"""The last good restart file is kept, although ``keep=1`` and the next one was due, and continues; a file of the same name is not
    overwritten"""
    s = solver(mode)
    w = RestartWriter(str(tmp_path / 'w_%05d.rst'), every=20, keep=1)
    s.model.monitors.append(w)
    with pytest.raises(NotFiniteError):
        s.run()
    assert len(w.files) == 1 and os.listdir(str(tmp_path)) == [os.path.basename(w.files[0])]
    size = os.path.getsize(w.files[0])
    with pytest.raises(NotFiniteError):
        save_restart(s, w.files[0])
    assert os.path.getsize(w.files[0]) == size
    q = solver(mode, bad=False)
    q.model.monitors.append(RestartWriter('', every=0))
    load_restart(q, w.files[0])
    q.model.loads[0].amplitude = Amplitude()                   # the input that lost the run, repaired
    assert 0.3 * T < q.t < 0.52 * T
    q.run()
    assert q.t == pytest.approx(T) and all(math.isfinite(x) for x in q.E.values())


@pytest.mark.parametrize('mode', MODES)
def test_end_of_a_run_without_output(mode):
    r"""The end of a run is an output too; a monitor that has stopped the run keeps its reason"""
    s = solver(mode)
    with pytest.raises((NotFiniteError, RuntimeError), match='not finite|time increment'):
        s.run()
    if mode in ('torch', 'compiled'):
        with pytest.raises(NotFiniteError):
            Controls(solver(mode)).run()
    s = solver(mode)
    s.model.monitors.append(StopCriteria())
    s.run()
    assert 'non-finite displacements' in s.model.monitors[0].reason


def test_last_row_and_frame(tmp_path):
    r"""Only the last row, or a frame, is not finite: the run has failed, not finished"""
    s = solver('compiled')
    with pytest.raises(NotFiniteError):
        AgentOutput(s, str(tmp_path / 'a'), hist_every=10 ** 6, handle_signals=False).run()
    assert open_run(str(tmp_path / 'a')).summary['state'] == 'failed'
    s = solver('compiled')
    with pytest.raises(NotFiniteError):
        AgentOutput(s, str(tmp_path / 'b'), hist_every=10 ** 6, fields_every=1, handle_signals=False).run()
    assert s.t < 0.6 * T
    s = solver('compiled')
    out = AgentOutput(s, str(tmp_path / 'c'), hist_dt=T / 20, handle_signals=False)
    with pytest.raises(NotFiniteError):
        out.run(controls=Controls(s))
    check_folder(str(tmp_path / 'c'), T / 20)


@pytest.mark.parametrize('mode', MODES)
def test_batch(mode, tmp_path):
    r"""Only the design concerned stops, in the way of the other failures of a design"""
    s = BatchSolver([model(mode, False), model(mode, True, 1.2), model(mode, False, 1.4)], device='cuda' if mode == 'cuda' else 'cpu',
                    device_time=mode in ('device', 'cuda'))
    for k in range(3):
        s.output(k, str(tmp_path / str(k)), hist_dt=T / 20, device_check_every=2)
    r = s.run_outputs()
    assert [q['state'] for q in r] == ['finished', 'failed', 'finished'] == [v.state for v in s.views]
    v = s.views[1]
    assert isinstance(v.error, FloatingPointError) and 'energies not finite' in v.reason and 0.49 * T < v.t < 0.6 * T
    assert os.path.exists(str(tmp_path / '1' / 'error.json'))
    assert all(np.isfinite(open_run(str(tmp_path / k)).history('ALLKE')).all() for k in '02')


def _process(rank, tmp, device_time, bad):
    m = model('compiled', bad)
    s = D.DistributedSolver(m, device_time=device_time)
    s.model.monitors.append(RestartWriter(os.path.join(tmp, 'w_%05d.rst'), every=20, keep=1))
    out = D.DistributedOutput(s, os.path.join(tmp, 'run'), hist_dt=T / 20, device_check_every=2, **(dict(handle_signals=False)))
    try:
        out.run()
        what = 'end'
    except NotFiniteError as e:
        what = str(e)
    with open(os.path.join(tmp, 'rank%d' % rank), 'w') as f:
        f.write(what)


@pytest.mark.parametrize('device_time', [False, True])
def test_two_processes(device_time, tmp_path):
    r"""Both processes stop with the error at the same output, and their restart files stay"""
    try:
        D.spawn(_process, 2, (str(tmp_path), device_time, True), threads=1, timeout=100.)
    except OSError as e:
        pytest.skip('no processes on this machine: %s' % e)
    a, b = ((tmp_path / ('rank%d' % k)).read_text() for k in (0, 1))
    assert a == b and 'energies not finite at t = ' in a
    check_folder(str(tmp_path / 'run'), T / 20)
    files = sorted(f for f in os.listdir(str(tmp_path)) if f.endswith('.rst'))
    assert len(files) == 2 and files == sorted(rank_path(files[0].split('_r')[0] + '.rst', k, 2) for k in (0, 1))


@pytest.mark.parametrize('mode', ['device'])
def test_energies_are_read_as_often_as_before(mode, monkeypatch):
    r"""No reading of the energies between two outputs, and none of their own at the end: the host reads them with the time"""
    s = solver(mode, bad=False)
    n, get = [], CrashSolver.E.fget

    def E(self):
        if self.__dict__.get('_E_t') is not None and self.__dict__['_E_cache'][0] != self.inc:
            n.append(self.inc)
        return get(self)
    monkeypatch.setattr(CrashSolver, 'E', property(E, CrashSolver.E.fset))
    s.run()
    assert n == [] and s.t == T
