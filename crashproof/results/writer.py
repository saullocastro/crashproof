r"""
Writers of the run folder (:mod:`crashproof.results.writer`)
============================================================

:class:`RunWriter` keeps the run folder of one run (layout and keys in
:mod:`crashproof.results.schema`): ``manifest.json`` (what was run), ``status.json`` (rewritten
atomically at most every ``status_every`` seconds), ``events.jsonl`` (append-only),
``summary.json`` (end of the run), ``error.json`` (failure), ``history.h5``
(:class:`HistoryWriter`) and ``fields.h5`` (:class:`FieldsWriter`). It does not know the solver:
the solver adapters (:class:`crashproof.explicit.agent_output.AgentOutput` for the general
solver, :mod:`crashproof.coupon_output` for the coupon solver) pass it the state.

JSON files are written with ``allow_nan=False``: a non-finite float becomes ``null`` and the
key path is listed in the ``notes`` of the file (:func:`json_safe`). ``status.json``,
``summary.json`` and ``manifest.json`` are written to a temporary file in the folder and
renamed over the old one (``os.replace``), so a reader never sees a partial file.

HDF5 files are opened, appended to and closed at each flush (no file stays open between
flushes; HDF5 file locking is off, as on NFS and Lustre it fails or blocks readers): a reader
opens them read-only at any time, and retries on the rare read during a flush
(:func:`crashproof.results.open_h5`).
"""
import datetime
import hashlib
import json
import math
import os
import socket
import subprocess
import sys
from time import monotonic as _mono
import traceback

import numpy as np

from crashproof.results.units import DIMENSIONS, unit_system

SCHEMA_VERSION = '1.0'
H5_MISSING = ('h5py is not installed: the arrays of a crashproof run folder (history.h5, fields.h5) '
              'need it (pip install h5py; on hpc12 it is in the conda env fex). Without it, pass '
              'arrays=False to write only the JSON files (manifest, status, events, summary).')


def require_h5py():
    r"""Import h5py or raise :class:`ImportError` with the message :data:`H5_MISSING`"""
    try:
        import h5py
    except ImportError as e:      # also when sys.modules['h5py'] is None
        raise ImportError(H5_MISSING) from e
    return h5py


def h5_file(path, mode):
    r"""``h5py.File`` without HDF5 file locking (unsupported on many network file systems)

    Parameters
    ----------
    path : str
        Name of the file.
    mode : str
        Mode of ``h5py.File``: ``'r'``, ``'a'``, ``'w'``.

    Returns
    -------
    h5py.File
        The open file.
    """
    h5py = require_h5py()
    try:
        return h5py.File(path, mode, locking=False)
    except TypeError:            # h5py < 3.5
        return h5py.File(path, mode)


def now_iso():
    r"""Current UTC time, ISO 8601 with seconds"""
    return datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


# ------------------------------------------------------------------------------------------------
# JSON
# ------------------------------------------------------------------------------------------------
def json_safe(obj, notes=None, path=''):
    r"""``obj`` with numpy/torch values as Python ones and non-finite floats as ``None``

    Parameters
    ----------
    obj : object
        Nested dicts, lists, tuples, numbers, strings, numpy arrays and scalars, 0-d torch tensors.
    notes : list, optional
        Receives ``'<path>: nan -> null'`` for each replaced non-finite float.
    path : str
        Path of ``obj`` in the outermost object, used in ``notes``. Default empty.

    Returns
    -------
    object
        The converted object.
    """
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, dict):
        return {str(k): json_safe(v, notes, '%s.%s' % (path, k) if path else str(k)) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v, notes, '%s[%d]' % (path, i)) for i, v in enumerate(obj)]
    if type(obj).__module__ == 'torch':
        obj = obj.detach().cpu().numpy() if hasattr(obj, 'detach') else obj
    if isinstance(obj, np.ndarray):
        return json_safe(obj.tolist(), notes, path)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        x = float(obj)
        if math.isfinite(x):
            return x
        if notes is not None:
            notes.append('%s: %s -> null' % (path or '.', 'nan' if x != x else ('inf' if x > 0 else '-inf')))
        return None
    if isinstance(obj, os.PathLike):
        return os.fspath(obj)
    return str(obj)


def dumps(obj, indent=None):
    r"""JSON text of :func:`json_safe` of ``obj`` (strict JSON: no NaN or Infinity)

    Parameters
    ----------
    obj : object
        Object to convert.
    indent : int, optional
        Indentation. Default ``None``: one line.

    Returns
    -------
    str
        The text.
    """
    return json.dumps(json_safe(obj), indent=indent, allow_nan=False, sort_keys=False)


def write_json_atomic(path, obj, indent=1, fsync=False):
    r"""Write ``obj`` (made safe, non-finite floats noted in ``obj['notes']``) atomically

    Parameters
    ----------
    path : str
        File to write; it is replaced in one step, so a reader never sees a part of it.
    obj : object
        Object to write.
    indent : int, optional
        Indentation. Default 1.
    fsync : bool
        Force the file to the disk before it is renamed. Default False.

    Returns
    -------
    object
        The object as written.
    """
    notes = []
    safe = json_safe(obj, notes)
    if notes and isinstance(safe, dict):
        safe['notes'] = list(safe.get('notes') or []) + notes
    text = json.dumps(safe, indent=indent, allow_nan=False)
    d = os.path.dirname(os.path.abspath(path))
    tmp = os.path.join(d, '.%s.%d.tmp' % (os.path.basename(path), os.getpid()))
    with open(tmp, 'w') as f:
        f.write(text)
        f.write('\n')
        if fsync:
            f.flush()
            os.fsync(f.fileno())
    os.replace(tmp, path)
    return safe


def file_sha256(path, block=1 << 20):
    r"""SHA-256 of a file (hex)

    Parameters
    ----------
    path : str
        Name of the file.
    block : int
        Number of bytes read at a time. Default 1 MiB.

    Returns
    -------
    str
        The digest.
    """
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            b = f.read(block)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def input_files(paths):
    r"""``[{path, sha256, bytes}]`` of the input files (``None`` entries skipped)

    Parameters
    ----------
    paths : iterable of str or None
        Names of the files.

    Returns
    -------
    list of dict
        One entry per file.
    """
    out = []
    for p in paths:
        if p is None:
            continue
        p = os.path.abspath(os.fspath(p))
        try:
            out.append(dict(path=p, sha256=file_sha256(p), bytes=os.path.getsize(p)))
        except OSError as e:
            out.append(dict(path=p, sha256=None, bytes=None, error=str(e)))
    return out


def _git(args, cwd):
    try:
        r = subprocess.run(['git'] + args, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                           timeout=10, universal_newlines=True)
        return r.stdout.strip() if r.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


_CODE = None


def code_info():
    r"""Version of crashproof: ``{version, path, git_commit, git_branch, git_dirty}`` (cached)"""
    global _CODE
    if _CODE is None:
        import crashproof
        d = os.path.dirname(os.path.abspath(crashproof.__file__))
        st = _git(['status', '--porcelain', '--untracked-files=no'], d)
        _CODE = dict(version=getattr(crashproof, '__version__', None), path=d,
                     git_commit=_git(['rev-parse', 'HEAD'], d),
                     git_branch=_git(['rev-parse', '--abbrev-ref', 'HEAD'], d),
                     git_dirty=None if st is None else bool(st))
    return dict(_CODE)


def environment_info():
    r"""Host, process, batch job and library versions"""
    v = {}
    for m in ('numpy', 'torch', 'h5py'):
        try:
            v[m] = __import__(m).__version__
        except Exception:      # noqa: BLE001 - optional
            v[m] = None
    return dict(host=socket.gethostname(), pid=os.getpid(), cwd=os.getcwd(), argv=list(sys.argv),
                python=sys.version.split()[0], job_id=os.environ.get('PBS_JOBID') or os.environ.get('SLURM_JOB_ID'),
                omp_num_threads=os.environ.get('OMP_NUM_THREADS'), versions=v)


# ------------------------------------------------------------------------------------------------
# HDF5 histories
# ------------------------------------------------------------------------------------------------
class HistoryWriter:
    r"""Time histories, one HDF5 dataset per quantity, written in chunks during the run

    Parameters
    ----------
    path : str or None
        ``history.h5``; ``None`` keeps the histories in memory only (no h5py needed).
    units : dict
        ``{dimension: unit}`` of the run (:func:`crashproof.results.units.unit_system`).
    compression : str or None
        ``'gzip'`` (default, level ``compression_opts``) with the shuffle filter.
    compression_opts : int
        Level of the gzip compression. Default 4.
    flush_s : float
        Wall-clock seconds between flushes to the file.

    Notes
    -----
    Rows are kept in memory and appended to the file at most every ``flush_s`` seconds; the
    last row stays in memory until the next flush (it can still be changed by
    :meth:`update_last`, for quantities known one increment later) and is written by
    :meth:`close`. Datasets: shape ``(n,)`` or ``(n, k)``, chunked along the rows, resizable;
    attributes ``units``, ``dimension``, ``description``, ``key`` (1 for the quantities in
    the summary), ``title`` (original column title, e.g. of ``th_to_csv``). File attributes:
    ``schema_version``, ``n_rows`` (rows written), ``complete`` (1 after :meth:`close`),
    ``columns`` (JSON list of the dataset paths in order).
    """

    def __init__(self, path, units=None, compression='gzip', compression_opts=4, flush_s=30.):
        if path is not None:
            require_h5py()
        self.path = path
        self.units = units or unit_system()['units']
        self.compression, self.copts = compression, compression_opts
        self.flush_s = float(flush_s)
        self.cols = {}            # name -> spec dict
        self.data = {}            # name -> list of values
        self.n = 0
        self.n_written = 0
        self._last_flush = _mono()
        self.closed = False

    def define(self, name, dimension='none', description='', key=False, shape=(), dtype='f8', title=None,
               allow_nan=False):
        r"""Declare a quantity (before or after rows exist; earlier rows get ``nan``)

        Parameters
        ----------
        name : str
            Name of the dataset.
        dimension : str
            Physical dimension, a key of the units (:data:`crashproof.results.units.DIMENSIONS`).
            Default ``'none'``.
        description : str
            Description stored with the dataset. Default empty.
        key : bool
            The quantity has metrics in the summary. Default False.
        shape : tuple of int
            Shape of one row. Default ``()``, a scalar.
        dtype : str
            Type in the file. Default ``'f8'``.
        title : str, optional
            Original title. Default ``None``: ``name``.
        allow_nan : bool
            ``nan`` is a regular value of this quantity (undefined or not computed), not counted
            by the ``finite`` check. Default False.

        Raises
        ------
        ValueError
            The dimension is unknown.
        """
        if name in self.cols:
            return
        if dimension not in DIMENSIONS:
            raise ValueError('unknown dimension %r (see crashproof.results.units.DIMENSIONS)' % dimension)
        self.cols[name] = dict(dimension=dimension, units=self.units.get(dimension, ''), description=description,
                               key=bool(key), shape=tuple(shape), dtype=np.dtype(dtype).str, title=title or name,
                               allow_nan=bool(allow_nan))
        fill = np.full(tuple(shape), np.nan) if shape else np.nan
        self.data[name] = [fill] * self.n

    def append(self, values):
        r"""Add a row: ``{name: value}``; undeclared names are declared (dimension ``'none'``),
        missing ones get ``nan``. Arrays are copied: a block may update its own in place later

        Parameters
        ----------
        values : dict
            Values by name.
        """
        for k in values:
            if k not in self.cols:
                v = np.asarray(values[k])
                self.define(k, shape=v.shape)
        for k, spec in self.cols.items():
            v = values.get(k, None)
            if v is None:
                v = np.full(spec['shape'], np.nan) if spec['shape'] else np.nan
            elif spec['shape']:
                v = np.array(v, dtype=float).reshape(spec['shape'])
            else:
                v = float(v)
            self.data[k].append(v)
        self.n += 1
        if self.path is not None and _mono() - self._last_flush > self.flush_s:
            self.flush()

    def update_last(self, values):
        r"""Change values of the last row (not yet written to the file)

        Parameters
        ----------
        values : dict
            New values by name.

        Raises
        ------
        RuntimeError
            The last row is already in the file, or there is none.
        """
        if self.n == 0 or self.n_written >= self.n:
            raise RuntimeError('no unwritten last row to update')
        for k, v in values.items():
            spec = self.cols[k]
            self.data[k][-1] = np.array(v, dtype=float).reshape(spec['shape']) if spec['shape'] else float(v)

    def array(self, name):
        r"""All rows of a quantity (numpy)

        Parameters
        ----------
        name : str
            Name of the quantity.

        Returns
        -------
        (n,) or (n, k) ndarray
            The rows.
        """
        return np.array(self.data[name], dtype=float)

    def arrays(self):
        r"""All rows of all quantities

        Returns
        -------
        dict
            The arrays by name.
        """
        return {k: self.array(k) for k in self.cols}

    def flush(self, final=False):
        r"""Append the rows not yet in the file (all but the last one unless ``final``)

        Parameters
        ----------
        final : bool
            Write the last row too. Default False.
        """
        self._last_flush = _mono()
        if self.path is None:
            return
        n1 = self.n if final else self.n - 1
        if n1 <= self.n_written and not final and os.path.exists(self.path):
            return
        n0 = self.n_written
        with h5_file(self.path, 'a') as f:
            if 'schema_version' not in f.attrs:
                f.attrs['schema_version'] = SCHEMA_VERSION
                f.attrs['description'] = 'crashproof time histories: one dataset per quantity, rows in time'
            for k, spec in self.cols.items():
                if k not in f:
                    shp = spec['shape']
                    kw = {}
                    if self.compression:
                        kw = dict(compression=self.compression, shuffle=True)
                        if self.compression == 'gzip':
                            kw['compression_opts'] = self.copts
                    ds = f.create_dataset(k, shape=(n0,) + shp, maxshape=(None,) + shp, dtype=spec['dtype'],
                                          chunks=(max(1, min(4096, 65536 // max(1, int(np.prod(shp))))),) + shp,
                                          fillvalue=np.nan, **kw)
                    for a in ('units', 'dimension', 'description', 'title'):
                        ds.attrs[a] = spec[a]
                    ds.attrs['key'] = int(spec['key'])
                    ds.attrs['allow_nan'] = int(spec['allow_nan'])
                ds = f[k]
                if n1 > n0:
                    ds.resize((n1,) + spec['shape'])
                    ds[n0:n1] = np.asarray(self.data[k][n0:n1], dtype=float)
            f.attrs['n_rows'] = max(n1, n0)
            f.attrs['columns'] = json.dumps(list(self.cols))
            f.attrs['complete'] = int(bool(final))
        self.n_written = max(n1, n0)

    def close(self):
        r"""Write the remaining rows; further calls do nothing"""
        if not self.closed:
            self.flush(final=True)
            self.closed = True


# ------------------------------------------------------------------------------------------------
# HDF5 fields
# ------------------------------------------------------------------------------------------------
#: element type names of fields.h5 (``mesh/element_type`` indexes this list)
ELEMENT_TYPES = ['line2', 'tria3', 'quad4', 'hex8', 'other', 'tet4', 'tet10', 'wedge6', 'line3']


class FieldsWriter:
    r"""Frames of node and element fields in ``fields.h5``

    Parameters
    ----------
    path : str
    units : dict
        ``{dimension: unit}`` of the run.
    float32 : bool
        Store the floating-point fields as float32 (half the size). The largest relative
        rounding error of the stored values, `\max |x_{32} - x| / |x|` over the non-zero finite
        values, is kept per dataset in the attribute ``float32_max_rel_error`` (at most
        `2^{-24} \approx 6\cdot10^{-8}` unless values leave the float32 range, counted in
        ``float32_overflow``).
    compression : str or None
        Filter of the datasets. Default ``'gzip'``.
    compression_opts : int
        Level of the gzip compression. Default 4.
    group : str
        Group of the file that holds the layout (a coupon of a batch). Default ``''``, the root.

    Notes
    -----
    Layout: ``mesh/`` (written once by :meth:`write_mesh`: ``X0`` (nn, 3), ``conn`` (ne, 8),
    or (ne, 10) with ten-node tetrahedra, node indices padded with -1, ``nen`` nodes per element, ``element_type`` (index into the
    file attribute ``element_types``), ``block``, ``part``, ``material`` (ids, -1 unknown),
    ``element_id``, ``node_id`` (deck identifiers when known)), ``frames/time`` and
    ``frames/increment`` (nf,), ``node/<name>`` (nf, nn[, k]) and ``element/<name>``
    (nf, ne[, k]), chunked one frame at a time, gzip and shuffle.
    """

    def __init__(self, path, units=None, float32=False, compression='gzip', compression_opts=4, group=''):
        require_h5py()
        self.path = path
        self.group = group.strip('/')
        self.units = units or unit_system()['units']
        self.float32 = bool(float32)
        self.compression, self.copts = compression, compression_opts
        self.specs = {}
        self.nf = 0
        self.nn = self.ne = None

    def _kw(self):
        if not self.compression:
            return {}
        kw = dict(compression=self.compression, shuffle=True)
        if self.compression == 'gzip':
            kw['compression_opts'] = self.copts
        return kw

    def _p(self, x):
        return '%s/%s' % (self.group, x) if self.group else x

    def write_mesh(self, X0, conn, nen, element_type, block=None, part=None, material=None, element_id=None,
                   node_id=None, attrs=None, mode='w'):
        r"""Write the mesh (once): see the class Notes. With a ``group`` (one mesh per coupon of a
        batch) the layout is below ``/<group>/`` and ``mode='a'`` adds it to an existing file.

        Parameters
        ----------
        X0 : (nn, 3) array_like
            Initial nodal coordinates, in the length unit of the run.
        conn : (ne, k) int array_like
            Node indices (0-based) of the elements, padded with -1.
        nen : (ne,) int array_like
            Number of nodes of each element.
        element_type : (ne,) int array_like
            Index of the type in the file attribute ``element_types``.
        block, part, material : (ne,) int array_like, optional
            Block, part and material identifiers. Default ``None``: unknown.
        element_id : (ne,) int array_like, optional
            Element identifiers of the deck. Default ``None``: unknown.
        node_id : (nn,) int array_like, optional
            Node identifiers of the deck. Default ``None``: unknown.
        attrs : dict, optional
            Further attributes. Default ``None``.
        mode : {'w', 'a'}
            Create the file (default) or add to it.
        """
        X0 = np.asarray(X0, float)
        conn = np.asarray(conn, np.int64)
        self.nn, self.ne = len(X0), len(conn)
        ne = self.ne
        full = lambda a, d: np.full(ne, d, np.int64) if a is None else np.asarray(a, np.int64)
        with h5_file(self.path, mode) as f:
            f.attrs['schema_version'] = SCHEMA_VERSION
            f.attrs['description'] = 'crashproof field frames: mesh once, node and element fields per frame'
            f.attrs['element_types'] = json.dumps(ELEMENT_TYPES)
            if self.group:
                grps = json.loads(f.attrs.get('groups', '[]'))
                f.attrs['groups'] = json.dumps(grps + [self.group])
            r = f.require_group(self.group) if self.group else f
            r.attrs['element_types'] = json.dumps(ELEMENT_TYPES)
            r.attrs['float_storage'] = 'float32' if self.float32 else 'float64'
            r.attrs['n_nodes'], r.attrs['n_elements'] = self.nn, ne
            r.attrs['n_frames'] = 0
            for k, v in (attrs or {}).items():
                r.attrs[k] = v if isinstance(v, (int, float, str)) else json.dumps(json_safe(v))
            g = r.create_group('mesh')
            kw = self._kw()
            for name, arr, dim, desc in (
                    ('X0', X0, 'length', 'initial nodal coordinates'),
                    ('conn', conn, 'none', 'element nodes (0-based node indices, padded with -1)'),
                    ('nen', np.asarray(nen, np.int8), 'count', 'nodes per element'),
                    ('element_type', np.asarray(element_type, np.int8), 'none', 'index into element_types'),
                    ('block', full(block, -1), 'none', 'element block (index in model.blocks)'),
                    ('part', full(part, -1), 'none', 'part identifier (-1 unknown)'),
                    ('material', full(material, -1), 'none', 'material identifier (-1 unknown)'),
                    ('element_id', full(element_id, -1), 'none', 'element identifier of the deck (-1 unknown)'),
                    ('node_id', np.full(self.nn, -1, np.int64) if node_id is None else np.asarray(node_id, np.int64),
                     'none', 'node identifier of the deck (-1 unknown)')):
                ds = g.create_dataset(name, data=arr, **(kw if arr.size > 1024 else {}))
                ds.attrs['units'] = self.units.get(dim, '')
                ds.attrs['dimension'] = dim
                ds.attrs['description'] = desc
            fr = r.create_group('frames')
            for name, dim, desc in (('time', 'time', 'time of the frame'), ('increment', 'count', 'increment')):
                ds = fr.create_dataset(name, shape=(0,), maxshape=(None,), dtype='f8' if name == 'time' else 'i8',
                                       chunks=(256,))
                ds.attrs['units'], ds.attrs['dimension'], ds.attrs['description'] = self.units.get(dim, ''), dim, desc
            r.create_group('node')
            r.create_group('element')

    def define(self, location, name, dimension='none', description='', dtype=None):
        r"""Declare a field (``location`` ``'node'`` or ``'element'``) before the first frame

        Parameters
        ----------
        location : {'node', 'element'}
            Where the field lives.
        name : str
            Name of the field.
        dimension : str
            Physical dimension, a key of the units. Default ``'none'``.
        description : str
            Description stored with the dataset. Default empty.
        dtype : str, optional
            Type in the file. Default ``None``: that of the data.
        """
        self.specs[(location, name)] = dict(dimension=dimension, description=description, dtype=dtype)

    def write_frame(self, t, inc, node=None, element=None):
        r"""Append one frame: ``node`` and ``element`` are ``{name: array (n[, k])}``

        Parameters
        ----------
        t : float
            Time, in the time unit of the run.
        inc : int
            Increment.
        node : dict, optional
            Nodal fields by name. Default ``None``.
        element : dict, optional
            Element fields by name. Default ``None``.

        Raises
        ------
        RuntimeError
            The mesh was not written.
        """
        if self.ne is None:
            raise RuntimeError('write_mesh first')
        with h5_file(self.path, 'a') as f:
            k = self.nf
            for loc, data, n in (('node', node or {}, self.nn), ('element', element or {}, self.ne)):
                for name, a in data.items():
                    a = np.asarray(a)
                    if a.shape[0] != n:
                        raise ValueError('%s/%s: %d rows, expected %d' % (loc, name, a.shape[0], n))
                    spec = self.specs.get((loc, name), {})
                    isf = a.dtype.kind == 'f'
                    dt = spec.get('dtype') or (('f4' if self.float32 else 'f8') if isf else a.dtype.str)
                    path = self._p('%s/%s' % (loc, name))
                    if path not in f:
                        ds = f.create_dataset(path, shape=(k,) + a.shape, maxshape=(None,) + a.shape, dtype=dt,
                                              chunks=(1,) + a.shape, fillvalue=np.nan if isf else 0, **self._kw())
                        dim = spec.get('dimension', 'none')
                        ds.attrs['units'] = self.units.get(dim, '')
                        ds.attrs['dimension'] = dim
                        ds.attrs['description'] = spec.get('description', '')
                        if isf and np.dtype(dt) == np.float32:
                            ds.attrs['float32_max_rel_error'] = 0.
                            ds.attrs['float32_overflow'] = 0
                    ds = f[path]
                    if ds.shape[0] < k + 1:
                        ds.resize((k + 1,) + a.shape)
                    if isf and ds.dtype == np.float32:
                        a64 = a.astype(np.float64)
                        a32 = a64.astype(np.float32)
                        fin = np.isfinite(a64)
                        nz = fin & (a64 != 0) & np.isfinite(a32)
                        err = float(np.max(np.abs(a32[nz].astype(np.float64) - a64[nz]) / np.abs(a64[nz]))) \
                            if nz.any() else 0.
                        ds.attrs['float32_max_rel_error'] = max(float(ds.attrs['float32_max_rel_error']), err)
                        ds.attrs['float32_overflow'] = int(ds.attrs['float32_overflow']) + \
                            int((fin & ~np.isfinite(a32)).sum())
                        ds[k] = a32
                    else:
                        ds[k] = a
            for name, v in (('time', float(t)), ('increment', int(inc))):
                ds = f[self._p('frames/' + name)]
                ds.resize((k + 1,))
                ds[k] = v
            # datasets not given in this frame keep their fill value (nan)
            for loc in ('node', 'element'):
                for name in f[self._p(loc)]:
                    ds = f[self._p(loc)][name]
                    if ds.shape[0] < k + 1:
                        ds.resize((k + 1,) + ds.shape[1:])
            (f[self.group] if self.group else f).attrs['n_frames'] = k + 1
        self.nf += 1


# ------------------------------------------------------------------------------------------------
# run folder
# ------------------------------------------------------------------------------------------------
_OWN = ('manifest.json', 'status.json', 'events.jsonl', 'summary.json', 'error.json', 'history.h5',
        'fields.h5', 'schema.json')


class RunWriter:
    r"""The run folder of one run (solver-independent; see the module docstring)

    Parameters
    ----------
    run_dir : str
        Folder (created). A folder that already holds a ``manifest.json`` raises
        :class:`FileExistsError` unless ``overwrite``, which deletes the files of the layout
        (only those).
    units : dict, optional
        :func:`crashproof.results.units.unit_system` of the run (default: undeclared).
    status_every : float
        Seconds between rewrites of ``status.json`` (default 10).
    arrays : bool
        Write ``history.h5`` (and allow ``fields.h5``); needs h5py. ``False``: JSON files only
        (the histories are kept in memory for the summary).
    float32_fields : bool
        Store the field frames as float32 (:class:`FieldsWriter`).
    history_flush : float
        Seconds between flushes of ``history.h5`` (default 30).
    overwrite : bool
        Replace the run that the folder holds. Default False.
    thresholds : dict, optional
        Thresholds of the quality checks replacing :data:`crashproof.results.metrics.DEFAULT_CHECKS`.

    Attributes
    ----------
    history : HistoryWriter
    fields : FieldsWriter or None
        Created by :meth:`open_fields`.
    """

    def __init__(self, run_dir, units=None, status_every=10., arrays=True, float32_fields=False,
                 history_flush=30., overwrite=False, thresholds=None):
        if arrays:
            require_h5py()
        self.dir = os.path.abspath(os.fspath(run_dir))
        os.makedirs(self.dir, exist_ok=True)
        if os.path.exists(self.p('manifest.json')):
            if not overwrite:
                raise FileExistsError('%s holds a run already (pass overwrite=True to replace it)' % self.dir)
        for f in _OWN:
            if os.path.exists(self.p(f)):
                os.remove(self.p(f))
        self.unitsys = units or unit_system()
        self.units = self.unitsys['units']
        self.status_every = float(status_every)
        self.arrays = bool(arrays)
        self.float32_fields = float32_fields
        self.thresholds = thresholds
        self.history = HistoryWriter(self.p('history.h5') if arrays else None, self.units, flush_s=history_flush)
        self.fields = None
        self.t_start = _mono()
        self.started_at = now_iso()
        self.wall_setup = None
        self.state = 'starting'
        self.n_events = 0
        self.n_by_level = {'info': 0, 'warning': 0, 'error': 0}
        self.last_warnings = []
        self._status_t = -1e300
        self._last = None          # (wall, time, inc) at the last status for the recent rate
        self._rate = None
        self.last_status = {}
        self.manifest = None
        self._ev = open(self.p('events.jsonl'), 'a')
        from crashproof.results.schema import write_schema
        write_schema(self.p('schema.json'))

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
        return os.path.join(self.dir, name)

    # -- manifest ------------------------------------------------------------------------------
    def write_manifest(self, model=None, solver=None, inputs=(), run=None, **extra):
        r"""Write ``manifest.json``

        Parameters
        ----------
        model, solver : dict, optional
            Model summary and solver settings (see the schema).
        inputs : sequence of str
            Input deck files (path, sha256 and size are recorded).
        run : dict, optional
            Run settings (see the schema).
        \*\*extra : object
            Further entries of the manifest.
        """
        man = dict(schema_version=SCHEMA_VERSION, kind='crashproof-run', created_at=self.started_at,
                   run_dir=self.dir, code=code_info(), environment=environment_info(),
                   inputs=input_files(inputs), units=self.unitsys, model=model or {}, solver=solver or {},
                   run=run or {}, output=dict(status_every_s=self.status_every, arrays=self.arrays,
                                              float32_fields=bool(self.float32_fields)))
        man.update(extra)
        self.manifest = write_json_atomic(self.p('manifest.json'), man)
        return self.manifest

    # -- events --------------------------------------------------------------------------------
    def event(self, type, message='', level='info', time=None, increment=None, **data):
        r"""Append one line to ``events.jsonl``: ``{wall_s, at, type, level, message, time,
        increment, data}``

        Parameters
        ----------
        type : str
            Type of the event.
        message : str
            Text. Default empty.
        level : {'info', 'warning', 'error'}
            Level. Default ``'info'``.
        time : float, optional
            Time of the run, in its time unit. Default ``None``.
        increment : int, optional
            Increment of the run. Default ``None``.
        \*\*data : object
            Further values, stored under ``data``.
        """
        rec = dict(wall_s=round(self.wall(), 3), at=now_iso(), type=type, level=level, message=str(message),
                   time=time, increment=increment)
        if data:
            rec['data'] = data
        notes = []
        rec = json_safe(rec, notes)
        if notes:
            rec['notes'] = notes
        self._ev.write(json.dumps(rec, allow_nan=False) + '\n')
        self._ev.flush()
        self.n_events += 1
        self.n_by_level[level] = self.n_by_level.get(level, 0) + 1
        if level in ('warning', 'error'):
            self.last_warnings.append('%s: %s' % (type, str(message)[:200]))
            self.last_warnings = self.last_warnings[-5:]
        return rec

    # -- status --------------------------------------------------------------------------------
    def wall(self):
        r"""Wall-clock seconds since the start of the run

        Returns
        -------
        float
            The time, s.
        """
        return _mono() - self.t_start

    def status_due(self):
        r"""True when ``status_every`` seconds have passed since the last ``status.json``"""
        return _mono() - self._status_t >= self.status_every

    def status(self, state=None, time=None, t_end=None, increment=None, dt=None, energies=None, force=False,
               **extra):
        r"""Rewrite ``status.json`` (if due or ``force``); returns True when written

        Parameters
        ----------
        state : str, optional
            New state of the run. Default ``None``: unchanged.
        time, t_end : float, optional
            Current and end time, in the time unit of the run.
        increment : int, optional
            Increment.
        dt : float, optional
            Time increment, in the time unit of the run.
        energies : dict, optional
            Energies by name, in the energy unit of the run.
        force : bool
            Write also when it is not due. Default False.
        \*\*extra : object
            Further entries.

        Returns
        -------
        bool
            The file was written.
        """
        if not force and not self.status_due():
            return False
        if state is not None:
            self.state = state
        w = self.wall()
        self._status_t = _mono()
        st = dict(schema_version=SCHEMA_VERSION, state=self.state, updated_at=now_iso(),
                  update_every_s=self.status_every, pid=os.getpid(), host=socket.gethostname(),
                  job_id=os.environ.get('PBS_JOBID') or os.environ.get('SLURM_JOB_ID'),
                  started_at=self.started_at, wall_s=w, time=time, t_end=t_end, increment=increment, dt=dt)
        prog = None
        if time is not None and t_end:
            prog = time / t_end
        st['progress'] = prog
        ws = w - (self.wall_setup or 0.)
        st['ms_per_increment'] = 1e3 * ws / increment if increment else None
        # recent rate (since the last status) for the ETA
        eta = recent = None
        if self._last is not None and time is not None and increment is not None:
            w0, t0, i0 = self._last
            if increment > i0 and w > w0:
                recent = 1e3 * (w - w0) / (increment - i0)
                r = (time - t0) / (w - w0)
                self._rate = r if self._rate is None else 0.5 * (self._rate + r)
        if self._rate and t_end is not None and time is not None and self._rate > 0:
            eta = max(0., (t_end - time) / self._rate)
        if time is not None and increment is not None:
            self._last = (w, time, increment)
        st['ms_per_increment_recent'] = recent
        st['eta_s'] = eta if self.state == 'running' else (0. if self.state == 'finished' else None)
        if energies is None:
            energies = self.last_status.get('energies')
        st['energies'] = energies or {}
        for k, v in self.last_status.items():        # keys of earlier writes not given now
            if k not in st and k not in extra and k not in ('history_rows', 'history_rows_in_file', 'field_frames',
                                                             'events', 'last_warnings', 'notes'):
                extra[k] = v
        st.update(extra)
        st['history_rows'] = self.history.n
        st['history_rows_in_file'] = self.history.n_written
        st['field_frames'] = self.fields.nf if self.fields is not None else 0
        st['events'] = dict(self.n_by_level, total=self.n_events)
        st['last_warnings'] = list(self.last_warnings)
        self.last_status = write_json_atomic(self.p('status.json'), st)
        return True

    # -- fields --------------------------------------------------------------------------------
    def open_fields(self):
        r"""Create the :class:`FieldsWriter` of ``fields.h5`` (once)"""
        if not self.arrays:
            raise RuntimeError('fields.h5 needs arrays=True (h5py)')
        if self.fields is None:
            self.fields = FieldsWriter(self.p('fields.h5'), self.units, float32=self.float32_fields)
        return self.fields

    # -- end -----------------------------------------------------------------------------------
    def files(self):
        r"""``{file: bytes}`` of the run folder"""
        out = {}
        for f in sorted(os.listdir(self.dir)):
            p = self.p(f)
            if os.path.isfile(p) and not f.startswith('.'):
                out[f] = os.path.getsize(p)
        return out

    def build_summary(self, state, stop_reason=None, time=None, t_end=None, increment=None, dt=None,
                      mass=None, eroded=None, energy_groups=None, key=None, extra=None, design=None):
        r"""Summary dictionary from the histories in memory (see :mod:`crashproof.results.metrics`)

        Parameters
        ----------
        state : str
            Final state of the run.
        stop_reason : str, optional
            Reason of the end.
        time, t_end : float, optional
            Last and end time, in the time unit of the run.
        increment : int, optional
            Last increment.
        dt : dict, optional
            Time-increment data (initial, smallest, largest), in the time unit of the run.
        mass : dict, optional
            Masses, in the mass unit of the run.
        eroded : dict, optional
            Numbers of deleted elements.
        energy_groups : dict, optional
            ``{label: prefix}``: energy histories ``prefix + 'ALLKE'`` etc. Default ``{'model':
            ''}``; groups without ``ALLKE``, ``ALLIE``, ``ALLWK`` are skipped.
        key : list of str, optional
            Quantities with metrics in the summary (default: those declared ``key``).
        extra : dict, optional
            Further entries.
        design : dict, optional
            Results of the design checks under ``strength`` and ``quasi_static``
            (:mod:`crashproof.explicit.failure_index`, :mod:`crashproof.explicit.quasi_static`), added to the
            summary and to its quality checks. Default ``None``.

        Returns
        -------
        dict
            The summary.
        """
        from crashproof.results import metrics as M
        H = self.history
        tcol = H.array('time') if 'time' in H.cols else np.arange(H.n, dtype=float)
        groups = energy_groups or {'model': ''}
        energy = {}
        for g, pre in groups.items():
            need = [pre + k for k in ('ALLKE', 'ALLIE', 'ALLWK')]
            if not all(n in H.cols for n in need) or H.n == 0:
                continue
            E = {k: H.array(pre + k) for k in ('ALLKE', 'ALLIE', 'ALLWK', 'ALLHG', 'ALLCT', 'ALLVD', 'ALLDMD', 'ALLPD', 'ALLCD')
                 if pre + k in H.cols}
            energy[g] = M.energy_metrics(E)
        keys = key if key is not None else [k for k, s in H.cols.items() if s['key']]
        metrics = {}
        for k in keys:
            if k in H.cols and H.n:
                m = M.history_metrics(tcol, H.array(k))
                metrics[k] = dict(units=H.cols[k]['units'], values=m) if isinstance(m, list) else \
                    dict(units=H.cols[k]['units'], **m)
        finite = all(np.isfinite(H.array(k)).all() for k, sp in H.cols.items() if not sp['allow_nan']) \
            if H.n else True
        if dt is None and 'dt' in H.cols and H.n:
            d = H.array('dt')
            d = d[np.isfinite(d) & (d > 0)]
            dt = dict(initial=float(d[0]), min=float(d.min()), max=float(d.max()), final=float(d[-1])) if len(d) else {}
        w = self.wall()
        ws = w - (self.wall_setup or 0.)
        s = dict(schema_version=SCHEMA_VERSION, state=state, stop_reason=stop_reason, started_at=self.started_at,
                 finished_at=now_iso(),
                 time=dict(final=time, end=t_end, reached=bool(time is not None and t_end is not None
                                                                and time >= t_end * (1 - 1e-9))),
                 increments=increment, wall_s=w, setup_s=self.wall_setup,
                 ms_per_increment=1e3 * ws / increment if increment else None,
                 dt=dt or {}, mass=mass or {}, eroded=eroded or {}, energy=energy, metrics=metrics)
        # flat energy fields of the first group (convenience)
        if energy:
            g0 = energy[next(iter(energy))]
            s['energy_balance'] = dict(g0['energy_balance'])
            s['ratios'] = dict(g0['ratios'])
            if len(energy) > 1:     # worst over the groups
                vals = [e['energy_balance']['error_max_abs'] for e in energy.values()
                        if e['energy_balance']['error_max_abs'] is not None]
                s['energy_balance']['error_max_abs'] = max(vals) if vals else None
                for r in ('hourglass_internal_max', 'kinetic_internal_max'):
                    vals = [e['ratios'].get(r) for e in energy.values() if e['ratios'].get(r) is not None]
                    s['ratios'][r] = max(vals) if vals else None
        s.update(design or {})
        s['checks'] = M.standard_checks(s, finite, self.thresholds)
        s['checks_passed'] = M.checks_passed(s['checks'])
        s['events'] = dict(self.n_by_level, total=self.n_events)
        s.update(extra or {})
        return s

    def finish(self, state='finished', stop_reason=None, status=None, **kw):
        r"""End of the run: flush the arrays, write ``summary.json`` and the final ``status.json``

        Parameters
        ----------
        state : str
            Final state. Default ``'finished'``.
        stop_reason : str, optional
            Reason of the end.
        status : dict, optional
            Arguments of the last :meth:`status` call (time, increment, ...).
        \*\*kw : object
            Further arguments of :meth:`build_summary`.

        Returns
        -------
        dict
            The summary.
        """
        self.history.close()
        self.state = state
        st = dict(status or {})
        self.event('run_end', 'run %s%s' % (state, (': ' + stop_reason) if stop_reason else ''),
                   level='info' if state in ('finished', 'stopped') else 'error',
                   time=st.get('time'), increment=st.get('increment'), stop_reason=stop_reason)
        s = self.build_summary(state, stop_reason, time=st.get('time'), t_end=st.get('t_end'),
                               increment=st.get('increment'), **kw)
        self.status(state=state, force=True, stop_reason=stop_reason, **st)
        s['files'] = self.files()
        s['files']['summary.json'] = None        # written now
        self.summary = write_json_atomic(self.p('summary.json'), s)
        self._ev.close()
        return self.summary

    def fail(self, exc, state='failed', status=None, context=None, **kw):
        r"""Failure: ``error.json`` (exception, traceback, context), then :meth:`finish` with
        ``state`` (``'failed'`` or ``'killed'``)

        Parameters
        ----------
        exc : BaseException
            The exception that ended the run.
        state : {'failed', 'killed'}
            Final state. Default ``'failed'``.
        status : dict, optional
            Arguments of the last :meth:`status` call.
        context : dict, optional
            Further entries of the context in ``error.json``.
        \*\*kw : object
            Further arguments of :meth:`finish`.

        Returns
        -------
        dict
            The summary; ``None`` when it could not be written.
        """
        st = dict(status or {})
        tb = traceback.format_exception(type(exc), exc, exc.__traceback__)
        err = dict(schema_version=SCHEMA_VERSION, state=state, at=now_iso(), type=type(exc).__name__,
                   module=type(exc).__module__, message=str(exc), traceback=''.join(tb)[-20000:],
                   context=dict(st, **(context or {}), wall_s=self.wall(),
                                last_warnings=list(self.last_warnings)))
        write_json_atomic(self.p('error.json'), err)
        self.event('error', '%s: %s' % (type(exc).__name__, exc), level='error', time=st.get('time'),
                   increment=st.get('increment'), exception=type(exc).__name__)
        try:
            return self.finish(state=state, stop_reason='%s: %s' % (type(exc).__name__, str(exc)[:300]),
                               status=st, **kw)
        except Exception as e2:        # noqa: BLE001 - keep the original error visible
            self.event('error', 'summary after failure failed: %r' % e2, level='error')
            return None
