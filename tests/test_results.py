"""Run folders for AI agents (:mod:`crashproof.results`, :mod:`crashproof.explicit.agent_output`,
:mod:`crashproof.coupon_output`).

A clamped shell strip of J2 Johnson-Cook shells pulled at its tip (the model of
``test_vtk_out.py``) is run with :class:`AgentOutput`; the files of its run folder are read back
and compared with values taken from the solver during the same run (histories through a
recording monitor, the final state for the last frame):

- round trip of every file: manifest, status, events, summary, error, history.h5, fields.h5
  (float64 equal to the solver arrays; float32 equal to their cast, with the recorded rounding
  error at most 2^-24);
- schema: the folder validates, every key written to the JSON files is documented in the schema;
- atomic status: a reader thread never sees a partial status.json while it is rewritten;
- failure path: an exception during the run writes error.json, a failed summary and the
  histories so far, and propagates; Ctrl-C gives state ``killed``;
- summary metrics equal values recomputed here with plain numpy from history.h5;
- h5py missing: a clear ImportError, ``arrays=False`` writes the JSON files only;
- the CLI summary (under 40 lines) and its JSON form;
- the OpenRadioss deck runner (``verif/crash/run_rad.py --run-dir``): every CSV column in
  history.h5 equal to the CSV to its last digit;
- the coupon driver (``verif/run_coupon.py --run-dir``): the ``_fd.csv`` columns in history.h5
  equal to the CSV to its last digit, fields.h5 frames equal to the npz frames.
"""
import json
import os
import subprocess
import sys
import threading
import warnings

import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
from crashproof.explicit.agent_output import AgentOutput, Probe, node_probe  # noqa: E402
from crashproof.results import SCHEMA, open_run, validate  # noqa: E402
from crashproof.results.cli import main as cli_main  # noqa: E402
from crashproof.results.units import unit_system  # noqa: E402
from crashproof.results.writer import RunWriter, json_safe, write_json_atomic  # noqa: E402

h5py = pytest.importorskip('h5py')
PY = sys.executable


def _strip():
    from test_vtk_out import _strip as s
    return s()


class Recorder:
    r"""Monitor that keeps the state of every increment (after AgentOutput in model.monitors)"""

    def __init__(self):
        self.rows = {}

    def after_step(self, s):
        self.rows[s.inc] = dict(time=s.t, dt=s.dt_prev, **dict(s.E), U=s.u.clone())


def _run(tmp_path, name='run', **kw):
    s, blk, conn = _strip()
    X = s.X0.numpy()
    tip = np.nonzero(X[:, 0] == 40.)[0]
    rec = Recorder()
    kw.setdefault('hist_dt', 0.01)
    kw.setdefault('fields_dt', 0.1)
    out = AgentOutput(s, str(tmp_path / name), units=('t', 'mm', 's'),
                      probes=[node_probe('tip_U', tip, 'U'), node_probe('tip_U1', tip, 'U', comp=0)], **kw)
    out.start()
    s.model.monitors.append(rec)
    rec.after_step(s)
    summ = out.run()
    return s, blk, out, rec, summ


@pytest.fixture(scope='module')
def run1(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('results')
    return (tmp / 'run',) + _run(tmp)


# ------------------------------------------------------------------------------------------------
def test_json_files_round_trip(run1):
    r"""Manifest, status, events, summary and schema read back equal to the solver state

    Exact comparison of counts, increments, times and energies. The run ends in state ``finished``
    with five field frames and no error file."""
    d, s, blk, out, rec, summ = run1
    r = open_run(d)
    man = r.manifest
    assert man['schema_version'] == SCHEMA['schema_version'] and man['kind'] == 'crashproof-run'
    assert man['model']['n_nodes'] == s.model.nn and man['model']['n_elements'] == 16
    assert man['model']['element_counts'] == {'quad4': 16}
    assert man['units']['units']['force'] == 'N' and man['units']['units']['energy'] == 'mJ'
    assert man['solver']['class'] == 'CrashSolver' and man['solver']['precision'] == 'fp64'
    assert man['code']['git_commit'] is None or len(man['code']['git_commit']) == 40
    st = r.status
    assert st['state'] == 'finished' and r.state == 'finished' and not st['stale']
    assert st['increment'] == s.inc and st['time'] == s.t and st['progress'] == pytest.approx(1.)
    assert st['energies'] == dict(s.E)
    ev = r.events()
    assert ev[0]['type'] == 'run_start' and ev[-1]['type'] == 'run_end'
    assert sum(e['type'] == 'field_frame' for e in ev) == 5
    sm = r.summary
    assert sm == summ and sm['state'] == 'finished' and sm['stop_reason'] == 'end time reached'
    assert sm['increments'] == s.inc and sm['time']['reached']
    assert sm['energy']['model']['energies_final'] == {k: v for k, v in s.E.items()}
    assert r.error is None
    assert set(sm['files']) >= {'manifest.json', 'status.json', 'events.jsonl', 'history.h5', 'fields.h5',
                                'schema.json'}
    assert json.load(open(os.path.join(d, 'schema.json'))) == json.loads(json.dumps(SCHEMA))


def test_history_round_trip(run1):
    r"""Every row of ``history.h5`` equals the solver state recorded at its increment, exactly

    The rows are the first increments at or after each multiple of ``hist_dt`` (rule of ``/TFILE``).
    Units, shapes, compression and the completion flag are checked too."""
    d, s, blk, out, rec, summ = run1
    r = open_run(d)
    H = r.histories()
    inc = H['increment'].astype(int)
    assert inc[0] == 0 and inc[-1] == s.inc and len(inc) == 41
    for k, i in enumerate(inc):            # every row equals the state of its increment
        row = rec.rows[i]
        assert H['time'][k] == row['time']
        for e in ('ALLKE', 'ALLIE', 'ALLHG', 'ALLWK', 'ALLCT'):
            assert H[e][k] == row[e]
        tip = np.nonzero(s.X0.numpy()[:, 0] == 40.)[0]
        assert np.array_equal(H['tip_U'][k], row['U'][tip].mean(0).numpy())
        assert H['tip_U1'][k] == H['tip_U'][k][0]
    # first row at or after each multiple of hist_dt (OpenRadioss /TFILE rule)
    t = H['time']
    for m in range(1, 40):
        k = np.searchsorted(t, m * 0.01 * (1 - 1e-12))
        assert t[k] >= m * 0.01 * (1 - 1e-12) and t[k - 1] < m * 0.01
    q = r.quantities()
    assert q['tip_U']['units'] == 'mm' and q['ALLIE']['units'] == 'mJ' and q['time']['units'] == 's'
    assert q['tip_U']['shape'] == [41, 3] and q['ALLIE']['key'] and not q['time']['key']
    with h5py.File(os.path.join(d, 'history.h5'), 'r') as f:
        ds = f['ALLIE']
        assert ds.compression == 'gzip' and ds.shuffle and ds.chunks is not None
        assert f.attrs['complete'] == 1 and f.attrs['n_rows'] == 41


def test_history_copies_arrays():
    r"""A row keeps its values when the caller changes the array in place afterwards"""
    from crashproof.results.writer import HistoryWriter
    h, x = HistoryWriter(None), np.array([1., 2.])
    h.append({'f': x})
    x[:] = 5.
    h.append({'f': x})
    h.update_last({'f': x})
    x[:] = 0.
    assert h.array('f').tolist() == [[1., 2.], [5., 5.]]


def test_fields_round_trip(run1):
    r"""Frames of ``fields.h5`` and the mesh equal the solver arrays exactly, in double precision

    The displacements of a frame in the middle are compared with the recorded state; units and
    element types are checked too."""
    d, s, blk, out, rec, summ = run1
    r = open_run(d)
    t, inc = r.frames()
    assert len(t) == 5 and t[-1] == s.t and inc[-1] == s.inc
    assert np.array_equal(r.field('node/U'), s.u.numpy())
    assert np.array_equal(r.field('node/U', frame=2), rec.rows[int(inc[2])]['U'].numpy())
    assert np.array_equal(r.field('element/PEEQ'), blk.sv[..., 0].max(1).values.numpy())
    assert np.array_equal(r.field('element/thickness'), blk.thk.numpy())
    assert r.field('element/active').dtype == np.uint8 and r.field('element/active').min() == 1
    m = r.mesh()
    from test_sections import strip
    X, conn = strip()
    assert np.array_equal(m['X0'], X) and np.array_equal(m['conn'][:, :4], conn) and (m['conn'][:, 4:] == -1).all()
    assert [m['element_types'][k] for k in set(m['element_type'])] == ['quad4']
    assert r.field_names()['node/U']['units'] == 'mm'
    assert r.field_names()['element/Mises']['units'] == 'MPa'


def test_fields_float32(tmp_path):
    r"""Single precision fields equal the solver arrays cast to ``float32``

    The recorded rounding error is at most `2^{-24}` (the unit round-off) and not below the error
    recomputed from the last frame."""
    s, blk, out, rec, summ = _run(tmp_path, float32_fields=True, hist_dt=0.1)
    r = open_run(tmp_path / 'run')
    U = r.field('node/U')
    assert U.dtype == np.float32 and np.array_equal(U, s.u.numpy().astype(np.float32))
    with h5py.File(tmp_path / 'run' / 'fields.h5', 'r') as f:
        err = f['node/U'].attrs['float32_max_rel_error']
        assert 0 < err <= 2. ** -24 and f['node/U'].attrs['float32_overflow'] == 0
        assert f.attrs['float_storage'] == 'float32'
    x = s.u.numpy()
    nz = x != 0
    assert err >= np.max(np.abs(x[nz].astype(np.float32).astype(float) - x[nz]) / np.abs(x[nz]))


def test_schema_valid_and_complete(run1):
    r"""The run folder validates, and the keys of its JSON files are documented in the schema

    Three optional keys (``stop_reason``, ``contact_rebuilds``, ``dt_min``) may be missing from the
    schema without failing the test."""
    d = str(run1[0])
    assert validate(d) == []
    keys = SCHEMA['files']
    for f in ('manifest.json', 'status.json', 'summary.json'):
        doc = set(keys[f]['keys'])
        written = set(json.load(open(os.path.join(d, f))))
        assert written - doc <= {'stop_reason', 'contact_rebuilds', 'dt_min'}, (f, written - doc)
    for line in open(os.path.join(d, 'events.jsonl')):
        assert set(json.loads(line)) <= set(keys['events.jsonl']['keys'])


def test_summary_metrics_from_histories(run1):
    r"""summary.json equals metrics recomputed with plain numpy from history.h5"""
    d = run1[0]
    r = open_run(d)
    H, sm = r.histories(), r.summary
    t = H['time']
    for k, m in sm['metrics'].items():
        y = H[k]
        if y.ndim == 1:
            j = int(np.argmax(np.abs(y)))
            assert m['peak'] == y[j] and m['t_peak'] == t[j] and m['final'] == y[-1]
            assert m['min'] == y.min() and m['max'] == y.max() and m['n'] == len(y)
        else:
            for c, mc in enumerate(m['values']):
                j = int(np.argmax(np.abs(y[:, c])))
                assert mc['peak'] == y[j, c] and mc['final'] == y[-1, c]
    tot = H['ALLKE'] + H['ALLIE'] + H['ALLCT']
    den = tot[0] + H['ALLWK'] - H['ALLWK'][0]
    ok = np.abs(den) > 1e-3 * np.abs(den).max()
    e = tot[ok] / den[ok] - 1
    eb = sm['energy_balance']
    assert eb['error_final'] == e[-1] and eb['error_max_abs'] == np.abs(e).max()
    ie = H['ALLIE']
    ok = ie > 1e-2 * ie.max()
    ra = sm['ratios']
    assert ra['hourglass_internal_max'] == (H['ALLHG'][ok] / ie[ok]).max()
    assert ra['kinetic_internal_final'] == (H['ALLKE'][ok] / ie[ok])[-1]
    ch = {c['name']: c for c in sm['checks']}
    assert ch['energy_balance']['value'] == eb['error_max_abs'] and ch['energy_balance']['passed']
    assert ch['completed']['passed'] and ch['finite']['passed']
    assert ch['hourglass_ratio']['passed'] == (ra['hourglass_internal_max'] <= 0.1)
    assert sm['checks_passed'] == all(c['passed'] is not False for c in sm['checks']
                                      if c['severity'] in ('error', 'warning'))
    assert sm['dt']['initial'] >= sm['dt']['min'] > 0 and sm['mass']['added_pct'] == 0.


def test_status_atomic(tmp_path):
    r"""A reader thread never sees a partial ``status.json`` while it is rewritten 1500 times

    Each read parses and has the full padding; more than 10 reads take place and no temporary file
    is left."""
    w = RunWriter(tmp_path / 'r', arrays=False, status_every=0.)
    stop = threading.Event()
    bad, n_read = [], [0]

    def reader():
        p = str(tmp_path / 'r' / 'status.json')
        while not stop.is_set():
            try:
                with open(p) as f:
                    txt = f.read()
            except FileNotFoundError:
                continue
            try:
                d = json.loads(txt)
                assert d['state'] == 'running' and len(d['pad']) == 5000
                n_read[0] += 1
            except Exception as e:      # noqa: BLE001
                bad.append(repr(e))
    th = threading.Thread(target=reader)
    th.start()
    try:
        for i in range(1500):
            w.status(state='running', time=float(i), t_end=1500., increment=i, pad='x' * 5000)
    finally:
        stop.set()
        th.join()
    assert not bad and n_read[0] > 10
    assert not [f for f in os.listdir(tmp_path / 'r') if f.endswith('.tmp')]


class _Boom:
    def __init__(self, inc, exc=RuntimeError):
        self.inc, self.exc = inc, exc

    def after_step(self, s):
        if s.inc == self.inc:
            raise self.exc('boom at increment %d' % s.inc)


@pytest.mark.parametrize('exc,state', [(RuntimeError, 'failed'), (KeyboardInterrupt, 'killed')])
def test_failure_writes_error(tmp_path, exc, state):
    r"""An exception or Ctrl-C in the run writes ``error.json`` and a failed summary, and propagates

    State ``failed`` or ``killed``, histories up to the increment of the failure, a folder that
    validates, and the monitor removed from the model."""
    s, blk, conn = _strip()
    s.model.monitors.append(_Boom(100, exc))
    out = AgentOutput(s, str(tmp_path / 'f'), hist_every=10)
    with pytest.raises(exc):
        out.run()
    r = open_run(tmp_path / 'f')
    err = r.error
    assert err['type'] == exc.__name__ and 'boom at increment 100' in err['message']
    assert 'after_step' in err['traceback'] and err['context']['increment'] == 100
    assert r.state == state and r.summary['state'] == state and not r.summary['checks_passed']
    assert r.history('increment')[-1] == 100 and len(r.history('increment')) == 11
    assert r.events(type='error')[0]['level'] == 'error'
    assert validate(str(tmp_path / 'f')) == []
    assert out not in s.model.monitors


def test_events_erosion_warning_sensor(tmp_path):
    r"""Erosion, a Python warning and a sensor each give one event with its data

    The summary counts the eroded element. With ``fields_at_end=False`` no ``fields.h5`` is written."""
    from crashproof.explicit.sensors import TimeSensor

    class Erode:
        def after_step(self, s):
            if s.inc == 50:
                blk.active[3] = False
                warnings.warn('element 3 eroded by the test', UserWarning)
    s, blk, conn = _strip()
    sen = TimeSensor(tdelay=0.2, name='t02')
    s.model.monitors += [sen, Erode()]
    out = AgentOutput(s, str(tmp_path / 'e'), hist_every=10, fields_at_end=False)
    with warnings.catch_warnings():
        warnings.simplefilter('always')
        out.run()
    r = open_run(tmp_path / 'e')
    er = r.events(type='erosion')
    assert len(er) == 1 and er[0]['data']['eroded'] == 1
    w = r.events(type='warning')
    assert len(w) == 1 and 'eroded by the test' in w[0]['message'] and w[0]['data']['category'] == 'UserWarning'
    se = r.events(type='sensor')
    assert len(se) == 1 and se[0]['time'] >= 0.2 and se[0]['data']['name'] == 't02'
    assert r.summary['eroded'] == dict(elements=1, total=16, fraction=1 / 16)
    assert r.history('eroded_elements')[-1] == 1 and not os.path.exists(tmp_path / 'e' / 'fields.h5')
    assert 'warning: element 3 eroded by the test' in r.status['last_warnings']


def test_json_nan_to_null(tmp_path):
    r"""NaN and infinity are written as ``null``, with a note on each; NumPy scalars become numbers"""
    notes = []
    d = json_safe({'a': float('nan'), 'b': [1., float('inf')], 'c': np.float32(2.5), 'd': np.int64(3)}, notes)
    assert d == {'a': None, 'b': [1., None], 'c': 2.5, 'd': 3} and notes == ['a: nan -> null', 'b[1]: inf -> null']
    p = str(tmp_path / 'x.json')
    write_json_atomic(p, {'x': float('nan')})
    txt = open(p).read()
    assert 'NaN' not in txt and json.loads(txt) == {'x': None, 'notes': ['x: nan -> null']}


def test_overwrite_protection(tmp_path):
    r"""An existing run folder raises ``FileExistsError``; ``overwrite=True`` clears its manifest"""
    w = RunWriter(tmp_path / 'o', arrays=False)
    w.write_manifest()
    with pytest.raises(FileExistsError):
        RunWriter(tmp_path / 'o', arrays=False)
    RunWriter(tmp_path / 'o', arrays=False, overwrite=True)
    assert not os.path.exists(tmp_path / 'o' / 'manifest.json')


def test_stale_status(tmp_path):
    r"""A ``running`` status with an old time stamp is reported as ``stale``, a run that probably died"""
    w = RunWriter(tmp_path / 's', arrays=False, status_every=1.)
    w.write_manifest()
    w.status(state='running', force=True, time=0.1, t_end=1., increment=10)
    p = tmp_path / 's' / 'status.json'
    d = json.load(open(p))
    d['updated_at'] = '2026-01-01T00:00:00Z'
    json.dump(d, open(p, 'w'))
    r = open_run(tmp_path / 's')
    assert r.state == 'stale' and r.status['age_s'] > 1e5
    assert 'probably died' in r.text()


def test_units():
    r"""Derived units of three unit systems against hand values; without units they read ``model``"""
    u = unit_system('g', 'mm', 'ms')['units']
    assert (u['force'], u['energy'], u['stress'], u['velocity'], u['impulse']) == ('N', 'mJ', 'MPa', 'm/s', 'N*ms')
    u = unit_system('kg', 'mm', 'ms')['units']
    assert (u['force'], u['energy'], u['stress']) == ('kN', 'J', 'GPa')
    u = unit_system('tonne', 'mm', 's')['units']
    assert (u['force'], u['energy'], u['stress']) == ('N', 'mJ', 'MPa')
    assert unit_system()['units']['energy'] == 'model'


def test_h5py_missing(tmp_path, monkeypatch):
    r"""Without h5py the writers raise ``ImportError``; ``arrays=False`` writes the JSON files only

    The summary metrics are still written and the folder validates; reading the histories raises."""
    monkeypatch.setitem(sys.modules, 'h5py', None)
    with pytest.raises(ImportError, match='h5py is not installed.*arrays=False'):
        RunWriter(tmp_path / 'a')
    s, blk, conn = _strip()
    s.model.T = 0.1
    with pytest.raises(ImportError, match='h5py'):
        AgentOutput(s, str(tmp_path / 'b'))
    summ = AgentOutput(s, str(tmp_path / 'c'), arrays=False, hist_every=5).run()
    files = sorted(os.listdir(tmp_path / 'c'))
    assert files == ['events.jsonl', 'manifest.json', 'schema.json', 'status.json', 'summary.json']
    assert summ['metrics']['ALLIE']['final'] == s.E['ALLIE'] and summ['state'] == 'finished'
    r = open_run(tmp_path / 'c')
    assert validate(str(tmp_path / 'c')) == [] and 'FINISHED' in r.text()
    with pytest.raises(ImportError, match='h5py is not installed'):
        r.histories()


def test_cli(run1, capsys):
    r"""Command line summary: under 40 lines, JSON form and validation

    ``python -m crashproof.results`` prints the same text as the function called here."""
    d = str(run1[0])
    assert cli_main([d]) == 0
    txt = capsys.readouterr().out
    lines = txt.strip().splitlines()
    assert len(lines) < 40 and 'state FINISHED' in lines[0] and 'checks' in txt and 'tip_U1' in txt
    assert cli_main([d, '--json']) == 0
    c = json.loads(capsys.readouterr().out)
    assert c['state'] == 'finished' and c['model']['n_elements'] == 16 and 'tip_U1' in c['key_results']
    assert cli_main([d, '--validate']) == 0 and 'schema: valid' in capsys.readouterr().out
    p = subprocess.run([PY, '-m', 'crashproof.results', d], cwd=ROOT, stdout=subprocess.PIPE,
                       universal_newlines=True)
    assert p.returncode == 0 and p.stdout.strip() == txt.strip()


# ------------------------------------------------------------------------------------------------
# drivers
DATA = os.path.join(HERE, 'data')


def test_run_rad_run_dir(tmp_path):
    r"""OpenRadioss deck runner: history.h5 th/ columns equal to the CSV to its last digit"""
    sys.path.insert(0, os.path.join(ROOT, 'verif', 'crash'))
    import csv
    from run_rad import run, th_names
    out = str(tmp_path / 'alm.csv')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        header, rows, s = run(os.path.join(DATA, 'radioss', 'AL_MEMBRANE_0000.rad'), out=out, verbose=False,
                              run_dir=str(tmp_path / 'alm'), fields_dt=0.05)
    r = open_run(tmp_path / 'alm')
    names = th_names(header)
    H = r.histories(*names)
    data = [[float(x) for x in row] for row in list(csv.reader(open(out)))[1:]]
    assert len(data) == len(rows) == len(H[names[0]]) == 200
    for j, n in enumerate(names):
        assert np.array_equal(H[n], np.array([row[j] for row in rows]), equal_nan=True), n
        assert all(float('%.10e' % a) == b or (a != a and b != b) for a, b in zip(H[n], (x[j] for x in data))), n
        assert r.quantities()[n]['title'] == header[j]
    assert r.quantities()[names[1]]['units'] == 'J'        # INTERNAL ENERGY, kg mm ms
    assert r.state == 'finished' and validate(str(tmp_path / 'alm')) == []
    assert r.manifest['inputs'][0]['path'].endswith('AL_MEMBRANE_0000.rad') and len(r.manifest['inputs']) == 2
    assert len(r.frames()[0]) == 3


def _coupon_deck(tmp_path, base='se_ny_shear'):
    txt = open(os.path.join(DATA, base + '.inp')).read()
    txt = txt.replace('*End Assembly', '*Nset, nset=TOPRPT, instance=I\n5, 6, 7, 8\n*End Assembly')
    import re
    txt = re.sub(r'(?m)^N[678], [123], [123], [^\n]*\n', '', txt)            # top nodes as one group TOPRPT
    txt = re.sub(r'(?m)^N5, ([123]), ', r'TOPRPT, \1, ', txt)
    p = tmp_path / 'cpn.inp'
    p.write_text(txt)
    return str(p)


def test_run_coupon_run_dir(tmp_path):
    r"""Coupon driver: history.h5 equal to _fd.csv to its last digit, fields.h5 equal to the npz"""
    deck = _coupon_deck(tmp_path)
    od = tmp_path / 'out'
    p = subprocess.run([PY, os.path.join(ROOT, 'verif', 'run_coupon.py'), deck, '--out-dir', str(od),
                        '--n-hist', '40', '--n-frames', '4', '--run-dir', str(od / 'run')], cwd=ROOT,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
    assert p.returncode == 0, p.stdout[-3000:]
    r = open_run(od / 'run')
    assert r.state == 'finished' and validate(str(od / 'run')) == []
    txt = open(od / 'cpn_fd.csv').read().splitlines()
    head = txt[0].split(',')
    data = [ln.split(',') for ln in txt[1:]]
    H = r.histories()
    assert len(H['time']) == len(data) == 41
    for j, k in enumerate(head):
        col = H[k]
        assert all('%.8g' % a == b for a, b in zip(col, (row[j] for row in data))), k
    npz = np.load(od / 'cpn_fields.npz')
    t, inc = r.frames()
    assert np.array_equal(t, npz['time'])
    for k in ('s11', 'peeq', 'le11', 'jmin'):
        f = r.field('element/' + k, frame=None)
        assert f.dtype == np.float64 and np.array_equal(f.astype(np.float32), npz[k]), k
    sm = r.summary
    assert sm['metrics']['F']['units'] == 'N' and sm['metrics']['ALLPD']['units'] == 'mJ'
    assert list(sm['energy']) == ['cpn'] and sm['energy_balance']['error_max_abs'] < 0.05
    man = r.manifest
    assert man['model']['n_coupons'] == 1 and man['solver']['class'] == 'Solver'
    assert man['inputs'][0]['sha256'] is not None


@pytest.mark.parametrize('fused', [False, True])
def test_run_coupon_damage_energy(tmp_path, fused):
    r"""Coupon driver on the ccf3d single element (torch and fused, per-coupon energies): the ccf3d
    dissipation is in the ALLDMD column, ALLPD = 0, ALLSE = ALLIE - ALLPD - ALLDMD (D200)"""
    deck = _coupon_deck(tmp_path, 'se_ccf_shear')
    od = tmp_path / 'out'
    p = subprocess.run([PY, os.path.join(ROOT, 'verif', 'run_coupon.py'), deck, '--out-dir', str(od),
                        '--n-hist', '20', '--n-frames', '2'] + (['--fused'] if fused else []), cwd=ROOT,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
    assert p.returncode == 0, p.stdout[-3000:]
    a = np.genfromtxt(od / 'cpn_fd.csv', delimiter=',', names=True)
    assert a.dtype.names[-1] == 'ALLDMD'
    assert np.all(a['ALLPD'] == 0.) and a['ALLDMD'][-1] > 0.05 * a['ALLIE'][-1]
    assert np.allclose(a['ALLSE'], a['ALLIE'] - a['ALLPD'] - a['ALLDMD'], rtol=0., atol=1e-7 * a['ALLIE'].max())  # %.8g


def test_coupon_output_batch_layout(tmp_path):
    r"""Batch layout: coupon quantities prefixed, one fields group per coupon"""
    from crashproof.build import model_from_deck
    from crashproof.coupon_output import CouponOutput
    from crashproof.solver import Solver
    m = model_from_deck(_coupon_deck(tmp_path))
    s = Solver(m)
    nn, ne = len(m.nodes), len(m.conn)
    co = CouponOutput(s, str(tmp_path / 'b'), [m, m], ['a', 'b'], [(0, ne), (0, ne)], [(0, nn), (0, nn)])
    for i in range(20):
        s.step()
        h = s.history()
        row = [s.t, -h['U_TOPRPT'][0], -h['RF_TOPRPT'][0]] + [h[k] for k in ('ALLWK', 'ALLSE', 'ALLPD', 'ALLVD',
                                                                               'ALLKE', 'ALLIE', 'ALLDMD')]
        co.history_row([row, [x * 2 for x in row]], [0, 0])
        if i % 10 == 9:
            for k in (0, 1):
                co.frame(k, {'s11': np.full(ne, float(i + k)), 'status': np.ones(ne)})
    summ = co.close()
    r = open_run(tmp_path / 'b')
    assert validate(str(tmp_path / 'b')) == [] and summ['state'] == 'stopped'      # T not reached
    assert np.array_equal(r.history('b/F'), 2 * r.history('a/F'))
    assert set(summ['energy']) == {'a', 'b'} and r.field_groups() == ['a', 'b']
    assert r.field('b/element/s11')[0] == 20. and len(r.frames('a')[0]) == 2
    assert r.mesh('a')['X0'].shape == (nn, 3)


def test_device_time_reads(tmp_path, monkeypatch):
    r"""Device-time mode: ``after_step`` reads the time (a host synchronisation on the GPU) only
    every ``device_check_every`` increments and the energies only for history rows"""
    from crashproof.explicit.solver import CrashSolver
    s, blk, conn = _strip()
    out = AgentOutput(s, str(tmp_path / 'd'), hist_dt=0.01, status_every=1e9, fields_at_end=False,
                      device_check_every=16)
    out.start()
    reads = {'t': 0, 'E': 0}
    tp, ep = CrashSolver.t, CrashSolver.E

    def count(k, p):
        def get(self):
            reads[k] += 1
            return p.fget(self)
        return property(get, p.fset)
    monkeypatch.setattr(CrashSolver, 't', count('t', tp))
    monkeypatch.setattr(CrashSolver, 'E', count('E', ep))
    s.device_time = True
    for k in range(64):
        s.inc += 1
        out.after_step(s)
    assert reads == {'t': 4, 'E': 0}
    s.device_time = False
    out.close()


def test_restart_with_output_attached(tmp_path):
    r"""A restart saved with AgentOutput in model.monitors loads into a model without it and
    continues bit for bit"""
    from crashproof.explicit.restart import load_restart, save_restart
    s, blk, conn = _strip()
    out = AgentOutput(s, str(tmp_path / 'r'), hist_every=5)
    out.start()
    for _ in range(50):
        s.step()
    save_restart(s, str(tmp_path / 'x.rst'))
    for _ in range(20):
        s.step()
    out.close()
    s2, _, _ = _strip()
    load_restart(s2, str(tmp_path / 'x.rst'))
    for _ in range(20):
        s2.step()
    assert s2.inc == s.inc and torch.equal(s2.u, s.u)


def test_radioss_units_blank_input_card_uses_work_units():
    r"""A blank input unit card of ``/BEGIN`` gives the work units; otherwise the input units hold

    A deck without units gives the default unit system."""
    from types import SimpleNamespace
    from crashproof.results.units import radioss_units, unit_system
    blank = SimpleNamespace(units={'input': ('', '', ''), 'work': ('g', 'mm', 'ms')})
    assert radioss_units(blank) == unit_system('g', 'mm', 'ms')
    both = SimpleNamespace(units={'input': ('kg', 'm', 's'), 'work': ('g', 'mm', 'ms')})
    assert radioss_units(both) == unit_system('kg', 'm', 's')
    assert radioss_units(SimpleNamespace(units=None)) == unit_system()


def test_sigterm_gives_killed_run_folder(tmp_path):
    r"""SIGTERM (batch walltime, scancel) during the run: state ``killed``, partial histories"""
    import signal

    class Term:
        def after_step(self, s):
            if s.inc == 100:
                os.kill(os.getpid(), signal.SIGTERM)
    s, blk, conn = _strip()
    s.model.monitors.append(Term())
    old = signal.getsignal(signal.SIGTERM)
    out = AgentOutput(s, str(tmp_path / 'k'), hist_every=10)
    with pytest.raises(SystemExit):
        out.run()
    assert signal.getsignal(signal.SIGTERM) == old       # handler restored
    r = open_run(tmp_path / 'k')
    assert r.state == 'killed' and r.summary['state'] == 'killed'
    assert 'SIGTERM' in r.error['message']
    assert r.history('increment')[-1] >= 100
    assert validate(str(tmp_path / 'k')) == []
