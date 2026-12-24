r"""
Run folders for AI agents and scripts (:mod:`crashproof.results`)
=================================================================

A crashproof run writes a self-describing *run folder* (layout and keys:
:mod:`crashproof.results.schema`, also written into every folder as ``schema.json``):

==================  ===================================================================
``manifest.json``   what was run: code version and git commit, inputs with sha256, units,
                    model summary (counts per element type, part, material), solver settings
``status.json``     alive and how far: state, time, increment, dt, wall time, ms per
                    increment, ETA, energies, last warnings (rewritten atomically)
``events.jsonl``    what happened: warnings, erosion, sensors, stops, contact rebuilds, errors
``summary.json``    the result: metrics of the key histories, energy balance, ratios, added
                    mass, eroded elements, quality checks with thresholds and pass/fail
``error.json``      on failure: exception, traceback, context
``history.h5``      time histories, one dataset per quantity (units as attributes)
``fields.h5``       field frames: mesh once, node and element fields per frame
==================  ===================================================================

Writers: :class:`crashproof.results.writer.RunWriter` (solver-independent),
:class:`crashproof.explicit.agent_output.AgentOutput` (general solver),
:mod:`crashproof.coupon_output` (coupon solver). Reader: :func:`open_run`; command line::

    python -m crashproof.results RUN_DIR [--json] [--events N] [--all-metrics]

prints a compact summary (under 40 lines) or, with ``--json``, the same as one JSON object.
The JSON parts are read without h5py; the arrays need h5py (an :class:`ImportError` says so).

Example::

    from crashproof.results import open_run
    r = open_run('runs/tube_v10')
    r.state                       # 'running', 'finished', 'failed', 'stale', ...
    r.summary['checks_passed']
    t, F = r.history('time'), r.history('th/RWALL_1_FNX')
    U = r.field('node/U', frame=-1)   # (nn, 3) at the last frame
"""
import datetime
import json
import os
import time as _time

import numpy as np

from crashproof.results.schema import SCHEMA, SCHEMA_VERSION, validate  # noqa: F401
from crashproof.results.metrics import history_metrics

__all__ = ['open_run', 'Run', 'list_runs', 'validate', 'SCHEMA', 'SCHEMA_VERSION']


def open_h5(path, retries=5, wait=0.5):
    r"""Open an HDF5 file of a run folder read-only, retrying while a writer flushes it

    Parameters
    ----------
    path : str
        Name of the file.
    retries : int
        Number of attempts. Default 5.
    wait : float
        Time between two attempts, s. Default 0.5.

    Returns
    -------
    h5py.File
        The open file.

    Raises
    ------
    OSError
        The last attempt failed.
    """
    from crashproof.results.writer import h5_file, require_h5py
    require_h5py()
    for k in range(retries):
        try:
            return h5_file(path, 'r')
        except OSError:
            if k == retries - 1:
                raise
            _time.sleep(wait)


def _read_json(path):
    for k in range(3):
        try:
            with open(path) as f:
                return json.load(f)
        except FileNotFoundError:
            return None
        except ValueError:            # should not happen (atomic writes); retry once
            _time.sleep(0.2)
    return None


def _age_s(iso):
    try:
        t = datetime.datetime.strptime(iso, '%Y-%m-%dT%H:%M:%SZ').replace(tzinfo=datetime.timezone.utc)
    except (TypeError, ValueError):
        return None
    return (datetime.datetime.now(datetime.timezone.utc) - t).total_seconds()


def list_runs(root):
    r"""Run folders (holding a ``manifest.json``) under ``root``, sorted by path

    Parameters
    ----------
    root : str
        Folder searched with all its subfolders.

    Returns
    -------
    list of str
        The run folders.
    """
    out = []
    for d, _, files in os.walk(root):
        if 'manifest.json' in files:
            out.append(d)
    return sorted(out)


class Run:
    r"""Reader of a run folder (lazy; the JSON files are re-read on each access)

    Parameters
    ----------
    path : str
        The run folder.
    """

    def __init__(self, path):
        self.path = os.path.abspath(os.fspath(path))
        if not os.path.isdir(self.path):
            raise FileNotFoundError(self.path)

    def p(self, name):
        r"""Path of a file of the run folder

        Parameters
        ----------
        name : str
            Name of the file.

        Returns
        -------
        str
            The path.
        """
        return os.path.join(self.path, name)

    # -- JSON ----------------------------------------------------------------------------------
    @property
    def manifest(self):
        r"""Content of ``manifest.json`` (dict, empty without the file)"""
        return _read_json(self.p('manifest.json')) or {}

    @property
    def status(self):
        r"""``status.json`` with ``age_s`` (seconds since its last write) and ``stale``"""
        st = _read_json(self.p('status.json')) or {}
        if st:
            age = _age_s(st.get('updated_at'))
            st['age_s'] = age
            every = st.get('update_every_s') or 10.
            msi = (st.get('ms_per_increment') or 0.) / 1e3
            st['stale'] = bool(st.get('state') in ('starting', 'running') and age is not None
                               and age > 3 * every + 60 + 10 * msi)
        return st

    @property
    def summary(self):
        r"""Content of ``summary.json`` (dict, ``None`` without the file)"""
        return _read_json(self.p('summary.json'))

    @property
    def error(self):
        r"""Content of ``error.json`` (dict, ``None`` without the file)"""
        return _read_json(self.p('error.json'))

    @property
    def state(self):
        r"""``status.json`` state, or ``'stale'`` for a run that stopped updating, ``'unknown'``
        without status"""
        st = self.status
        if not st:
            return 'unknown'
        return 'stale' if st.get('stale') else st.get('state', 'unknown')

    def events(self, type=None, level=None, last=None):
        r"""Events (list of dicts), filtered by ``type`` and ``level`` (str or tuple), the
        ``last`` ones

        Parameters
        ----------
        type : str or tuple of str, optional
            Types to keep. Default ``None``: all.
        level : str or tuple of str, optional
            Levels to keep. Default ``None``: all.
        last : int, optional
            Number of events from the end. Default ``None``: all.

        Returns
        -------
        list of dict
            The events, in the order of the file.
        """
        out = []
        try:
            with open(self.p('events.jsonl')) as f:
                for line in f:
                    try:
                        e = json.loads(line)
                    except ValueError:        # a line being written
                        continue
                    if type is not None and e.get('type') not in ((type,) if isinstance(type, str) else type):
                        continue
                    if level is not None and e.get('level') not in ((level,) if isinstance(level, str) else level):
                        continue
                    out.append(e)
        except FileNotFoundError:
            pass
        return out[-last:] if last else out

    def files(self):
        r"""``{file: bytes}``"""
        return {f: os.path.getsize(self.p(f)) for f in sorted(os.listdir(self.path))
                if os.path.isfile(self.p(f)) and not f.startswith('.')}

    # -- histories -----------------------------------------------------------------------------
    def quantities(self):
        r"""``{name: {units, dimension, description, key, shape}}`` of ``history.h5`` (ordered)"""
        if not os.path.exists(self.p('history.h5')):
            return {}
        with open_h5(self.p('history.h5')) as f:
            cols = json.loads(f.attrs.get('columns', '[]'))
            out = {}
            for c in cols:
                if c in f:
                    ds = f[c]
                    out[c] = dict(units=ds.attrs.get('units', ''), dimension=ds.attrs.get('dimension', ''),
                                  description=ds.attrs.get('description', ''), key=bool(ds.attrs.get('key', 0)),
                                  title=ds.attrs.get('title', c), shape=list(ds.shape))
            return out

    def history(self, name):
        r"""One history (numpy array, rows written so far)

        Parameters
        ----------
        name : str
            Name of the history.

        Returns
        -------
        (n,) or (n, k) ndarray
            The rows.
        """
        with open_h5(self.p('history.h5')) as f:
            n = int(f.attrs.get('n_rows', f[name].shape[0]))
            return f[name][:n]

    def histories(self, *names):
        r"""Several histories at once ``{name: array}`` (all when no name is given)

        Parameters
        ----------
        *names : str
            Names of the histories. Default: all.

        Returns
        -------
        dict
            The arrays by name.
        """
        with open_h5(self.p('history.h5')) as f:
            n = int(f.attrs.get('n_rows', 0))
            names = names or json.loads(f.attrs.get('columns', '[]'))
            return {k: f[k][:n] for k in names}

    def metrics(self, name, time='time'):
        r"""Metrics of a history (:func:`crashproof.results.metrics.history_metrics`)

        Parameters
        ----------
        name : str
            Name of the history.
        time : str
            Name of the abscissa. Default ``'time'``.

        Returns
        -------
        dict or list of dict
            The metrics; one dict per component of a vector history.
        """
        h = self.histories(time, name)
        return history_metrics(h[time], h[name])

    # -- fields --------------------------------------------------------------------------------
    def field_groups(self):
        r"""Groups of ``fields.h5`` (one per coupon of a batch; ``['']`` for one mesh)"""
        with open_h5(self.p('fields.h5')) as f:
            return json.loads(f.attrs.get('groups', '[""]'))

    def frames(self, group=''):
        r"""``(time, increment)`` arrays of the field frames (of ``group``)

        Parameters
        ----------
        group : str
            Group of a coupon in a batch. Default ``''``.

        Returns
        -------
        time : (nf,) ndarray
            Times of the frames, in the time unit of the run.
        increment : (nf,) ndarray
            Increments of the frames.
        """
        g = (group.strip('/') + '/') if group else ''
        with open_h5(self.p('fields.h5')) as f:
            return f[g + 'frames/time'][:], f[g + 'frames/increment'][:]

    def field(self, name, frame=-1):
        r"""A field (``'node/U'``, ``'element/PEEQ'``, ``'<group>/element/d1'``, ...) at one frame
        (index, negative from the end) or all frames (``frame=None``)

        Parameters
        ----------
        name : str
            Name of the dataset.
        frame : int, optional
            Index of the frame; ``None``: all. Default -1, the last one.

        Returns
        -------
        ndarray
            Values per node or element, with a leading axis of the frames when ``frame`` is
            ``None``.
        """
        with open_h5(self.p('fields.h5')) as f:
            ds = f[name]
            return ds[:] if frame is None else ds[frame]

    def mesh(self, group=''):
        r"""The ``mesh/`` datasets (of ``group``) and the element type names

        Parameters
        ----------
        group : str
            Group of a coupon in a batch. Default ``''``.

        Returns
        -------
        dict
            The arrays by name and ``element_types``, a list of str.
        """
        g = (group.strip('/') + '/') if group else ''
        with open_h5(self.p('fields.h5')) as f:
            out = {k: f[g + 'mesh'][k][:] for k in f[g + 'mesh']}
            out['element_types'] = json.loads(f.attrs['element_types'])
            return out

    def field_names(self):
        r"""``{'node/U': {units, shape}, ...}``"""
        if not os.path.exists(self.p('fields.h5')):
            return {}
        with open_h5(self.p('fields.h5')) as f:
            out = {}
            for grp in json.loads(f.attrs.get('groups', '[""]')):
                g = (grp + '/') if grp else ''
                for loc in ('node', 'element'):
                    for k in f[g + loc]:
                        ds = f[g + loc][k]
                        out['%s%s/%s' % (g, loc, k)] = dict(units=ds.attrs.get('units', ''), shape=list(ds.shape),
                                                            dtype=str(ds.dtype))
            return out

    def validate(self):
        r"""Problems of the folder against the schema (:func:`crashproof.results.schema.validate`)"""
        return validate(self.path)

    # -- compact views -------------------------------------------------------------------------
    def compact(self, n_events=3, all_metrics=False):
        r"""Compact dictionary for an agent: state, progress, model, key results, checks, files

        Parameters
        ----------
        n_events : int
            Number of last events included. Default 3.
        all_metrics : bool
            Include the metrics of every history. Default False.

        Returns
        -------
        dict
            The dictionary, see :func:`crashproof.results.cli.compact`.
        """
        from crashproof.results.cli import compact
        return compact(self, n_events=n_events, all_metrics=all_metrics)

    def text(self, n_events=3, all_metrics=False):
        r"""Compact text summary (what ``python -m crashproof.results`` prints)

        Parameters
        ----------
        n_events : int
            Number of last events included. Default 3.
        all_metrics : bool
            Include the metrics of every history. Default False.

        Returns
        -------
        str
            The text.
        """
        from crashproof.results.cli import text
        return text(self.compact(n_events=n_events, all_metrics=all_metrics))

    def __repr__(self):
        return 'Run(%r, state=%r)' % (self.path, self.state)


def open_run(path):
    r"""Open a run folder (:class:`Run`)

    Parameters
    ----------
    path : str
        The run folder.

    Returns
    -------
    Run
        Reader of the folder.
    """
    return Run(path)
