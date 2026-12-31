r"""
Run folder of a general-solver run (:mod:`crashproof.explicit.agent_output`)
============================================================================

:class:`AgentOutput` writes the run folder of :mod:`crashproof.results` (manifest, status,
events, summary, error, ``history.h5``, ``fields.h5``) for a
:class:`~crashproof.explicit.solver.CrashSolver`. It is a monitor (``after_step(solver)``): it
attaches itself to ``model.monitors`` (or is given to
:class:`~crashproof.explicit.sensors.Controls`) and does, after an increment, only what is due:

- history row: every ``hist_every`` increments or at the first increment at or after each
  multiple of ``hist_dt`` (the rule of OpenRadioss ``/TFILE``), and at the start and the end;
- field frame: the same with ``fields_every`` / ``fields_dt``;
- ``status.json``: when ``status_every`` wall seconds have passed (one clock read per
  increment otherwise).

In the device-time mode of the solver (time, increment and energies on the GPU) the history
and frame times are tested every ``device_check_every`` increments (reading the time is a
host synchronisation), so the rows are at the first *checked* increment after each multiple of
``hist_dt``; with ``hist_every`` no extra synchronisation is made. A history row reads the
energies (one synchronisation, as any history output).

Default history (one dataset each): ``time``, ``increment``, ``dt``, ``wall_s``, ``ALLKE``,
``ALLIE``, ``ALLHG``, ``ALLWK``, ``ALLCT``, ``ALLDMD``, ``ALLPD``, ``ALLCD``, ``energy_error`` (streaming value, see the Notes),
``eroded_elements``, the probes of blocks (and of the hooks in ``model.walls`` and ``model.rigid``,
e.g. :class:`~crashproof.explicit.pretension.PretensionSection`) that define ``agent_probes(index, Probe)`` (e.g.
:class:`~crashproof.explicit.fastener.Fasteners`: force, damage and failure of each connector)
and the user probes (:func:`node_probe`, :class:`Probe`).

Events: ``run_start``, ``warning`` (Python warnings issued during the run), ``erosion`` (count
of eroded elements grew, tested at history rows and status writes), ``sensor`` (a sensor of the
monitors became active), ``contact_rebuilds`` (broad-phase rebuilds since the last status),
``dt_drop`` (the increment fell below 1/2, 1/4, ... of the initial one), ``short_increment`` (it fell below 1 % of the
first one: the element, joint, contact or node that sets it and what to do,
:mod:`crashproof.explicit.short_increment`), ``energy_error``
(:math:`|e|` above ``energy_error_event``, then each doubling), ``contact_energy`` (a contact has done net work on the model, once for each:
:class:`~crashproof.explicit.contact_audit.ContactWork`), ``nonfinite``, ``field_frame``,
``stop``, ``error``, ``run_end``.

Example::

    from crashproof.explicit.agent_output import AgentOutput, node_probe
    s = solver_from_radioss(model)
    out = AgentOutput(s, 'runs/tube', hist_dt=0.01, fields_dt=0.5,
                      probes=[node_probe('impactor_U', nodes=[17], what='U', comp=2)])
    out.run()             # s.run() with the output; error.json and state failed on an exception
"""
import math
import os
import signal
import threading
import warnings

import numpy as np
import torch

from crashproof.explicit.contact_audit import ContactWork
from crashproof.explicit.finite import NotFiniteError, check_energies
from crashproof.results.units import radioss_units, unit_system
from crashproof.results.writer import ELEMENT_TYPES, RunWriter

_ENERGY = ('ALLKE', 'ALLIE', 'ALLHG', 'ALLWK', 'ALLCT', 'ALLDMD', 'ALLPD', 'ALLCD')
_EDESC = {'ALLKE': 'kinetic energy (full-step velocity, translations and rotations)',
          'ALLIE': 'internal energy of the elements incl. hourglass',
          'ALLHG': 'hourglass energy', 'ALLWK': 'external work incl. reactions and rigid walls',
          'ALLCT': 'contact energy',
          'ALLDMD': 'energy dissipated by damage (part of ALLIE)',
          'ALLPD': 'plastic dissipation (part of ALLIE)',
          'ALLCD': 'energy dissipated by viscoelasticity (creep dissipation, part of ALLIE)'}


class Probe:
    r"""A user history: ``fn(solver)`` returns a float or a fixed-size array

    Parameters
    ----------
    name : str
        Dataset name in ``history.h5``.
    fn : callable
        ``fn(solver) -> float or array``.
    dimension : str
        See :data:`crashproof.results.units.DIMENSIONS` (``'force'``, ``'length'``, ...).
    description : str
    key : bool
        Report its metrics in ``summary.json`` (default True).
    shape : tuple
        ``()`` for a scalar, ``(k,)`` for a vector.
    """

    def __init__(self, name, fn, dimension='none', description='', key=True, shape=()):
        self.name, self.fn, self.dimension, self.description = name, fn, dimension, description
        self.key, self.shape = key, tuple(shape)


def node_probe(name, nodes, what='U', comp=None, reduce=None, key=True, description=None):
    r"""Probe of nodal values: displacement, velocity, reaction, force or position

    The value is one component or the vector, reduced over the nodes by their mean or sum.

    Parameters
    ----------
    name : str
        Name of the history dataset.
    nodes : int or sequence of int
        Nodes (0-based).
    what : {'U', 'V', 'RF', 'F', 'FC', 'X'}
        Displacement, half-step velocity, reaction, external force, contact force or current
        position. Default ``'U'``.
    comp : {0, 1, 2}, optional
        Component of a scalar history. Default ``None``: the vector, shape (3,).
    reduce : {'mean', 'sum'}, optional
        Reduction over ``nodes``. Default ``'sum'`` for forces, ``'mean'`` otherwise.
    key : bool
        Mark the history as a key quantity of the run folder. Default True.
    description : str, optional
        Description stored with the dataset. Default: made from ``what`` and ``reduce``.

    Returns
    -------
    Probe
        The probe, to be given to :class:`AgentOutput` in ``probes``.
    """
    idx = np.atleast_1d(np.asarray(nodes, np.int64))
    attr = {'U': 'u', 'V': 'v', 'RF': 'rf', 'F': 'fext', 'FC': 'fcont'}
    dim = {'U': 'length', 'V': 'velocity', 'RF': 'force', 'F': 'force', 'FC': 'force', 'X': 'length'}[what]
    red = reduce or ('sum' if dim == 'force' else 'mean')
    cache = {}

    def fn(s):
        t = cache.get('i')
        if t is None:
            t = cache['i'] = torch.as_tensor(idx, device=s.dev)
        x = (s.X0 + s.u)[t] if what == 'X' else getattr(s, attr[what])[t]
        x = x.sum(0) if red == 'sum' else x.mean(0)
        x = x.detach().cpu().numpy()
        return float(x[comp]) if comp is not None else x
    desc = description or '%s %s of %d node(s)%s' % (red, what, len(idx), '' if comp is None else ', component %d' % comp)
    return Probe(name, fn, dim, desc, key, () if comp is not None else (3,))


class _Killed(SystemExit):
    pass


# ------------------------------------------------------------------------------------------------
def _elem_type(nen, c, kind=None):
    if kind in ('tet4', 'tet10', 'wedge6', 'line3'):
        return np.full(len(c), ELEMENT_TYPES.index(kind))
    if nen == 4:
        return np.where(c[:, 2] == c[:, 3], ELEMENT_TYPES.index('tria3'), ELEMENT_TYPES.index('quad4'))
    k = {2: 'line2', 3: 'tria3', 8: 'hex8'}.get(nen, 'other')
    return np.full(len(c), ELEMENT_TYPES.index(k))


def _np(x):
    return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)


def _conn(b):
    from crashproof.explicit.vtk_out import connectivity
    return connectivity(b)


def model_summary(model, solver=None):
    r"""Model summary of the manifest: counts per element type, block, part and material

    Parameters
    ----------
    model : CrashModel
        The model.
    solver : CrashSolver, optional
        Not used. Default ``None``.

    Returns
    -------
    dict
        JSON-ready entries of the manifest; ``radioss`` holds the reader notes of an OpenRadioss
        model.
    """
    info = getattr(model, 'radioss', None)
    deck = getattr(info, 'deck', None)
    blocks, counts, parts, mats = [], {}, {}, {}
    ne_tot = 0
    for ib, b in enumerate(model.blocks):
        c = _conn(b)
        ne, nen = c.shape
        et = _elem_type(nen, c, getattr(b, 'elem_type', None))
        names = [ELEMENT_TYPES[k] for k in np.unique(et)]
        for k in np.unique(et):
            counts[ELEMENT_TYPES[k]] = counts.get(ELEMENT_TYPES[k], 0) + int((et == k).sum())
        pid = getattr(b, 'part_id', None)
        mat = getattr(b, 'material', None)
        bi = dict(index=ib, type=type(b).__name__, element='/'.join(names), n_elements=int(ne),
                  nodes_per_element=int(nen), material=type(mat).__name__ if mat is not None else None)
        if pid is not None:
            bi['part_id'] = int(pid)
            dp = (getattr(deck, 'parts', {}) or {}).get(int(pid), {})
            if dp:
                bi['part_title'] = dp.get('title', '')
                mid = dp.get('mat_ID')
                bi['material_id'] = mid
                dm = (getattr(deck, 'mats', {}) or {}).get(mid, {})
                bi['material_law'] = dm.get('law')
                bi['material_title'] = dm.get('title')
            parts[str(pid)] = dict(title=bi.get('part_title', ''), n_elements=int(ne), block=type(b).__name__,
                                   material_id=bi.get('material_id'))
        mkey = str(bi.get('material_id', bi['material']))
        m = mats.setdefault(mkey, dict(model=bi['material'], law=bi.get('material_law'), title=bi.get('material_title'),
                                       n_elements=0))
        m['n_elements'] += int(ne)
        blocks.append(bi)
        ne_tot += ne
    contacts = []
    itype = getattr(info, 'inter_type', {}) or {}
    rev = {id(v): k for k, v in (getattr(info, 'interfaces', {}) or {}).items()}
    for c in model.contacts:
        k = rev.get(id(c))
        contacts.append(itype.get(k, type(c).__name__) if k is not None else type(c).__name__)
    rot = np.zeros(model.nn, bool) if model.rot is None else np.asarray(model.rot, bool)
    out = dict(name=(getattr(deck, 'runname', '') or getattr(deck, 'title', '')) if deck is not None else None,
               n_nodes=int(model.nn), n_rot_nodes=int(rot.sum()), n_elements=int(ne_tot), element_counts=counts,
               block_types={k: sum(1 for b in blocks if b['type'] == k) for k in sorted({b['type'] for b in blocks})},
               n_parts=len(parts) or None, n_materials=len(mats), parts=parts, materials=mats, blocks=blocks,
               n_rigid_bodies=len(model.rigid), contacts=contacts, n_walls=len(model.walls),
               n_prescribed=len(model.prescribed), n_loads=len(model.loads),
               monitors=[type(m).__name__ for m in model.monitors], t_end=model.T,
               initial_velocity=model.v0 is not None, added_mass_nodes=int(np.count_nonzero(model.added_mass))
               if model.added_mass is not None else 0)
    if info is not None:
        out['radioss'] = dict(unsupported=list(info.unsupported)[:50], notes=list(info.notes)[:50],
                              tfile=info.tfile, n_th_groups=len(info.th))
    return out


def _unscaled_mass(s):
    m = 0.
    for b in s.model.blocks:
        m += float(b.masses(torch.ones_like(b.stable_dt()))[0].sum())
    if s.model.added_mass is not None:
        m += float(np.sum(s.model.added_mass))
    return m


def solver_summary(s):
    r"""Solver settings of the manifest

    Parameters
    ----------
    s : CrashSolver
        The solver, after its setup.

    Returns
    -------
    dict
        JSON-ready entries: class, device, precision, time-step factors, mass scaling, compiled
        paths and threads.
    """
    m = s.model
    hgv = sorted({b.hg_visc_energy for b in m.blocks if hasattr(b, 'hg_visc_energy')})
    fused = dict(blocks=sum(1 for b in m.blocks if hasattr(b, 'forces_dev')),
                 contacts=sum(1 for c in m.contacts if hasattr(c, 'forces_dev')),
                 rigid=sum(1 for r in m.rigid if type(r).__name__.startswith('Fused')))
    if m.ams is not None:
        ms = dict(kind='selective (AMS)', dt_target=getattr(m.ams, 'dtmin', None))
    elif m.dt_min_target:
        ms = dict(kind='conventional', dt_target=m.dt_min_target)
    elif getattr(getattr(m, 'radioss', None), 'noda_mass', None) is not None:
        ms = dict(kind='nodal contact (/DT/NODA/CST)')
    else:
        ms = dict(kind='none')
    dev = s.dev
    return {'class': type(s).__name__, 'device': str(dev),
            'device_name': torch.cuda.get_device_name(dev) if dev.type == 'cuda' else None,
            'dtype': str(s.dtype).replace('torch.', ''), 'precision': 'fp64' if s.dtype == torch.float64 else 'fp32',
            'device_time': bool(s.device_time), 'cuda_graph': bool(getattr(s, 'cuda_graph', False)),
            'dt_factor': m.dt_factor, 'dt_initial': float(s.dt), 'dt_element': float(s.dt_elem), 'dt_nodal': m.dt_nodal, 'mass_scaling': ms,
            'hg_visc_energy': None if not hgv else hgv[0] if len(hgv) == 1 else 'mixed',
            'fused': fused, 'torch_threads': torch.get_num_threads()}


# ------------------------------------------------------------------------------------------------
class AgentOutput:
    r"""Run folder of a :class:`~crashproof.explicit.solver.CrashSolver` run (monitor)

    Parameters
    ----------
    solver : CrashSolver
        Created, before the first increment.
    run_dir : str
        The run folder (:class:`crashproof.results.writer.RunWriter`).
    hist_dt, hist_every : float, int, optional
        History interval in time or in increments (default: 200 rows over ``model.T``).
        ``hist_dt=0`` and ``hist_every=0``: no automatic rows (the caller adds them with
        :meth:`record_history`).
    fields_dt, fields_every : float, int, optional
        Field-frame interval (default: no frames except with ``fields_at_end``).
    fields_at_end : bool
        Write a frame at the start and at the end (default True when no interval is given and
        ``arrays``).
    probes : list of Probe
        User histories.
    units : tuple or dict, optional
        ``(mass, length, time)`` or :func:`~crashproof.results.units.unit_system`; default the
        ``/BEGIN`` units of an OpenRadioss model, else undeclared.
    inputs : list of str
        Input files (sha256 in the manifest); default the starter (and engine) deck.
    status_every : float
        Wall seconds between ``status.json`` writes (10).
    arrays : bool
        Write HDF5 (needs h5py).
    float32_fields : bool
        Field frames in float32 (rounding error recorded).
    node_fields : sequence of str
        Of ``'U'``, ``'V'``, ``'ROT'``, ``'A'``, ``'RF'``.
    element_fields : sequence of str or None
        Of ``active``, ``thickness``, ``S``, ``Mises``, ``PEEQ``, ``EINT`` (``None``: all).
    attach : bool
        Append to ``model.monitors`` in :meth:`start` (default True; ``False`` when it is given
        to :class:`~crashproof.explicit.sensors.Controls`).
    device_check_every : int
        Device-time mode: increments between time checks for ``hist_dt`` / ``fields_dt``.
    capture_warnings, handle_signals : bool
        Log Python warnings as events; turn SIGTERM/SIGINT (batch walltime, Ctrl-C) into a
        ``killed`` run folder (main thread only).
    energy_error_event : float
        Magnitude of the energy error that triggers an ``energy_error`` event (0.05).
    contact_work_limit : float, optional
        Share of the energy of the model that a contact may give out before a warning and a ``contact_energy`` event
        (:class:`~crashproof.explicit.contact_audit.ContactWork`, default 0.05; 0: no check).
    thresholds : dict, optional
        Quality-check thresholds (:data:`crashproof.results.metrics.DEFAULT_CHECKS`).
    overwrite : bool
        Replace a run already stored in ``run_dir``. Default False: raise ``FileExistsError``.
    run_info : dict, optional
        Extra keys of ``manifest.json["run"]``.
    history_flush : float
        Wall seconds between flushes of the history file. Default 30.
    strength : StrengthAssessment, optional
        Reserve factors of plies and metals (:mod:`crashproof.explicit.failure_index`): element fields ``RF``,
        ``RF_ply``, ``RF_point``, ``RF_ip``, ``RF_mode``, ``RF_time``, the key ``strength`` of the summary and the
        check ``reserve_factor``. ``True``: the strengths of the materials. Evaluated at the history interval
        unless the object has its own. Default ``None``: off.
    quasi_static : QuasiStatic, optional
        Quasi-static verdict (:mod:`crashproof.explicit.quasi_static`): histories ``QS_*``, the key
        ``quasi_static`` of the summary and the check of the same name. ``True``: the default criteria.
        Default ``None``: off.

    Notes
    -----
    The ``energy_error`` history is computed while running, with the reference of the first
    row and the denominator tested against the largest one so far; ``summary.json`` recomputes
    the error from the energy histories (:func:`crashproof.results.metrics.energy_error`).

    Restart files (:mod:`crashproof.explicit.restart`) leave this object out
    (``restart_state = False``): a restart saved with the output attached loads into a model
    without it, and a continued run writes a new run folder.
    """

    restart_state = False

    def __init__(self, solver, run_dir, hist_dt=None, hist_every=None, fields_dt=None, fields_every=None,
                 fields_at_end=None, probes=(), units=None, inputs=None, status_every=10., arrays=True,
                 float32_fields=False, node_fields=('U', 'V', 'ROT'), element_fields=None, attach=True,
                 device_check_every=16, capture_warnings=True, handle_signals=True, energy_error_event=0.05, contact_work_limit=None,
                 thresholds=None, overwrite=False, run_info=None, history_flush=30., strength=None, quasi_static=None):
        s = self.s = solver
        self._old_show, self._old_sig = None, {}         # set by start(); fail() may come before
        m = s.model
        if strength or quasi_static:
            if type(s).__module__.rsplit('.', 1)[-1] == 'distributed':       # also the gathered view of process 0
                raise NotImplementedError('strength and quasi_static are not available in a distributed run')
            from .failure_index import StrengthAssessment
            from .quasi_static import QuasiStatic
            strength = StrengthAssessment() if strength is True else strength
            quasi_static = QuasiStatic() if quasi_static is True else quasi_static
        self.strength, self.quasi_static = strength or None, quasi_static or None
        if self.strength is not None:            # errors of the rules before the run folder is made
            own = hist_dt is None and hist_every is None
            self.strength.setup(s, hist_every, m.T / 200. if own else hist_dt)
        info = getattr(m, 'radioss', None)
        if units is None:
            units = radioss_units(info.deck) if info is not None else unit_system()
        elif isinstance(units, (tuple, list)):
            units = unit_system(*units)
        if inputs is None:
            inputs = []
            if info is not None and getattr(info.deck, 'path', ''):
                inputs.append(info.deck.path)
                eng = (info.engine or {}).get('path')
                if eng:
                    inputs.append(eng)
        self.inputs = inputs
        self.w = RunWriter(run_dir, units, status_every=status_every, arrays=arrays, float32_fields=float32_fields,
                           history_flush=history_flush, overwrite=overwrite, thresholds=thresholds)
        if hist_dt is None and hist_every is None:
            hist_dt = m.T / 200.
        self.hist_dt, self.hist_every = hist_dt or 0., hist_every or 0
        self.fields_dt, self.fields_every = fields_dt or 0., fields_every or 0
        if fields_at_end is None:
            fields_at_end = bool(arrays)
        self.fields_at_end = fields_at_end and arrays
        self.probes = list(probes)
        # blocks with their own output (e.g. fasteners: force, damage, failed per connector)
        for ib, b in enumerate(m.blocks):
            if hasattr(b, 'agent_probes'):
                names = {p.name for p in self.probes}
                self.probes += [p for p in b.agent_probes(ib, Probe) if p.name not in names]
        # hooks with their own output (e.g. pretension sections in model.walls)
        for ib, b in enumerate(list(m.walls) + list(m.rigid)):
            if hasattr(b, 'agent_probes'):
                names = {p.name for p in self.probes}
                self.probes += [p for p in b.agent_probes(ib, Probe) if p.name not in names]
        self.node_fields = tuple(node_fields)
        self.element_fields = element_fields
        self.attach = attach
        self.dev_every = max(1, int(device_check_every))
        self.capture_warnings, self.handle_signals = capture_warnings, handle_signals
        self.ee_event = energy_error_event
        self.contact_work = ContactWork(contact_work_limit)
        self.run_info = run_info or {}
        self.started = self.closed = False
        self.stop = False

    # -- set-up --------------------------------------------------------------------------------
    def _define_history(self):
        H = self.w.history
        H.define('time', 'time', 'simulated time')
        H.define('increment', 'count', 'increment number')
        H.define('dt', 'time', 'last time increment')
        H.define('wall_s', 'wall_time', 'wall seconds since the start of the output')
        for k in _ENERGY:
            H.define(k, 'energy', _EDESC[k], key=True)
        H.define('energy_error', 'ratio', 'energy balance error, streaming (summary.json recomputes it); nan while '
                 'undefined (0/0 at the start)', allow_nan=True)
        H.define('eroded_elements', 'count', 'elements eroded (inactive)')
        for p in self.probes:
            H.define(p.name, p.dimension, p.description, key=p.key, shape=p.shape)
        if self.quasi_static is not None:
            for k, d, desc, shape in self.quasi_static.HISTORIES:
                H.define(k, d, desc, shape=shape)

    def _mesh(self):
        m = self.s.model
        info = getattr(m, 'radioss', None)
        conns, nen, et, blk, part, mat, eid = [], [], [], [], [], [], []
        deck = getattr(info, 'deck', None)
        width = max([8] + [_conn(b).shape[1] for b in m.blocks])
        for ib, b in enumerate(m.blocks):
            c = _conn(b)
            ne, k = c.shape
            pad = np.full((ne, width), -1, np.int64)
            pad[:, :k] = c
            conns.append(pad)
            kind = getattr(b, 'elem_type', None)
            et.append(_elem_type(k, c, kind))
            nen.append(np.where(et[-1] == ELEMENT_TYPES.index('tria3'), 3, k) if k == 4 and kind is None
                       else np.full(ne, k))
            blk.append(np.full(ne, ib))
            pid = getattr(b, 'part_id', None)
            part.append(np.full(ne, -1 if pid is None else int(pid)))
            mid = ((getattr(deck, 'parts', {}) or {}).get(int(pid), {}) or {}).get('mat_ID') if pid is not None else None
            mat.append(np.full(ne, -1 if mid is None else int(mid)))
            e = getattr(b, 'elem_id', None)
            eid.append(np.asarray(e, np.int64) if e is not None else np.full(ne, -1))
        cat = lambda x, d=np.int64: np.concatenate(x).astype(d) if x else np.zeros(0, d)
        node_id = np.asarray(deck.node_id, np.int64) if deck is not None and len(getattr(deck, 'node_id', [])) == m.nn \
            else None
        F = self.w.open_fields()
        F.write_mesh(np.asarray(m.X0, float), np.concatenate(conns) if conns else np.zeros((0, 8), np.int64),
                     cat(nen, np.int8), cat(et, np.int8), cat(blk), cat(part), cat(mat), cat(eid), node_id)
        for k, d, desc in (('U', 'length', 'displacement'), ('V', 'velocity', 'half-step velocity'),
                           ('ROT', 'angle', 'rotation vector (sum of w dt)'), ('A', 'acceleration', 'acceleration'),
                           ('RF', 'force', 'reaction at prescribed dofs')):
            F.define('node', k, d, desc)
        for k, d, desc in (('active', 'none', '1 alive, 0 eroded'), ('thickness', 'length', 'current thickness'),
                           ('S', 'stress', 'mean stress over the points (shell 11 22 12 element frame; solid 11 22 33 '
                                           '12 23 13)'), ('Mises', 'stress', 'largest von Mises stress over the points'),
                           ('PEEQ', 'strain', 'largest equivalent plastic strain over the points'),
                           ('EINT', 'energy', 'internal energy of the element')):
            F.define('element', k, d, desc, dtype='u1' if k == 'active' else None)
        from crashproof.explicit.vtk_out import LINE_FIELDS, STATE_FIELDS, line_field_names, state_field_names
        self._state_fields = state_field_names(m.blocks) + line_field_names(m.blocks)
        for k, _, desc in STATE_FIELDS:
            if k in self._state_fields:
                F.define('element', k, 'temperature' if k == 'TEMP' else 'none', desc)
        for k, d, desc in LINE_FIELDS:                       # beams and trusses
            if k in self._state_fields:
                F.define('element', k, d, desc)
        if self.strength is not None:
            for k, d, desc in self.strength.FIELDS:
                F.define('element', k, d, desc, dtype=None if k in ('RF', 'RF_time') else 'i4')

    def start(self):
        r"""Manifest, first status, ``run_start`` event, first history row and frame"""
        if self.started:
            return
        self.started = True
        s, w = self.s, self.w
        m = s.model
        man = w.write_manifest(model=model_summary(m, s), solver=solver_summary(s), inputs=self.inputs,
                               run=dict(t_end=m.T, hist_dt=self.hist_dt, hist_every=self.hist_every,
                                        fields_dt=self.fields_dt, fields_every=self.fields_every,
                                        probes=[p.name for p in self.probes], **self.run_info))
        self.mass_unscaled = _unscaled_mass(s)
        if self.quasi_static is not None:
            self.quasi_static.setup(s)
        if self.strength is not None:
            self.strength.evaluate()
        self.n_elem = man['model']['n_elements']
        self._define_history()
        self.dt0 = float(s.dt)
        self.dt_min = self.dt_max = self.dt0
        self._dt_level = 1
        self._ee_level = self.ee_event
        self._eroded = 0
        self._E0 = None
        self._den_max = 0.
        self._nonfinite = False
        self._short_seen = False
        self._sensors = self._find_sensors()
        self._rebuilds = self._wrap_contacts()
        self._rebuilds_last = 0
        self._last_hist_inc = self._last_frame_inc = -1
        self._next_h = self._next_f = 0.
        self._install_hooks()
        w.event('run_start', 'run started: %d nodes, %d elements, t_end %g' % (m.nn, self.n_elem, m.T),
                time=0., increment=int(s.inc))
        if w.arrays and (self.fields_dt or self.fields_every or self.fields_at_end):
            self._mesh()
        if self.hist_dt or self.hist_every:        # else the caller adds the rows
            self.record_history()
        if w.arrays and (self.fields_dt or self.fields_every or self.fields_at_end):
            self.write_frame()
        self._advance_marks(float(s.t))
        self._status(force=True, state='running')
        if self.attach and self not in m.monitors:
            m.monitors.append(self)
        w.wall_setup = w.wall()          # output set-up; ms per increment counts from here

    def _find_sensors(self):
        from crashproof.explicit.sensors import Sensor, StopCriteria
        out = []
        for x in self.s.model.monitors:
            if isinstance(x, Sensor):
                out.append(x)
            if isinstance(x, StopCriteria):
                out += [y for y in x.sensors if isinstance(y, Sensor)]
        uniq = []
        for x in out:
            if all(x is not y for y in uniq):
                uniq.append(x)
        self._sensor_seen = set()
        return uniq

    def add_sensors(self, sensors):
        r"""Watch more sensors (e.g. the items of a :class:`~crashproof.explicit.sensors.Controls`)

        Parameters
        ----------
        sensors : iterable
            Sensors to watch; objects without ``active`` and sensors already watched are skipped.
        """
        for x in sensors:
            if hasattr(x, 'active') and all(x is not y for y in self._sensors):
                self._sensors.append(x)

    def _wrap_contacts(self):
        r"""Count the broad-phase rebuilds of the contacts (instance-level wrappers, results unchanged)"""
        box = [0]
        for c in self.s.model.contacts:
            c0 = getattr(c, 'contact', c)           # GatedContact
            for meth in ('_rebuild', 'rebuild_dev'):
                f = getattr(c0, meth, None)
                if f is None or getattr(f, '_agent_wrapped', False):
                    continue

                def wrapped(*a, _f=f, **k):
                    box[0] += 1
                    return _f(*a, **k)
                wrapped._agent_wrapped = True
                wrapped._agent_orig = f
                setattr(c0, meth, wrapped)
        return box

    def _unwrap_contacts(self):
        for c in self.s.model.contacts:
            c0 = getattr(c, 'contact', c)
            for meth in ('_rebuild', 'rebuild_dev'):
                f = c0.__dict__.get(meth)
                if f is not None and getattr(f, '_agent_wrapped', False):
                    del c0.__dict__[meth]

    def _install_hooks(self):
        self._old_show = None
        if self.capture_warnings:
            self._old_show = warnings.showwarning
            out = self

            def show(message, category, filename, lineno, file=None, line=None):
                try:
                    out.w.event('warning', str(message), level='warning', category=category.__name__,
                                where='%s:%s' % (os.path.basename(str(filename)), lineno))
                except Exception:       # noqa: BLE001 - never break the run for an event
                    pass
                out._old_show(message, category, filename, lineno, file, line)
            warnings.showwarning = show
        self._old_sig = {}
        if self.handle_signals and threading.current_thread() is threading.main_thread():
            def handler(signum, frame):
                raise _Killed('signal %s' % signal.Signals(signum).name)
            for sg in (signal.SIGTERM,):
                try:
                    self._old_sig[sg] = signal.signal(sg, handler)
                except (ValueError, OSError):
                    pass

    def _remove_hooks(self):
        if self._old_show is not None:
            warnings.showwarning = self._old_show
            self._old_show = None
        for sg, h in self._old_sig.items():
            try:
                signal.signal(sg, h)
            except (ValueError, OSError):
                pass
        self._old_sig = {}
        self._unwrap_contacts()

    # -- per increment -------------------------------------------------------------------------
    def _advance_marks(self, t):
        if self.hist_dt:
            while self._next_h <= t * (1 + 1e-12):
                self._next_h += self.hist_dt
        if self.fields_dt:
            while self._next_f <= t * (1 + 1e-12):
                self._next_f += self.fields_dt

    def _sensor_events(self, s, look=True):
        r"""Write an event for each sensor that became active. The states that are on the device (device-time mode) are read only when
        ``look`` is set; the event has the time and the increment of the activation all the same"""
        new = [x for x in self._sensors if id(x) not in self._sensor_seen]
        on_dev = [x for x in new if isinstance(x.__dict__.get('_act'), torch.Tensor)]
        ids = {id(x) for x in on_dev}
        at = {}
        if on_dev and look:
            t = torch.stack([x.__dict__['_tac'] for x in on_dev]).tolist()
            i = torch.stack([x.__dict__['_iac'] for x in on_dev]).tolist()
            at = {id(x): (a, k) for x, a, k in zip(on_dev, t, i) if k >= 0}
        for x in new:
            t, inc = at.get(id(x), (None, None)) if id(x) in ids else (float(s.t), s.inc) if x.active else (None, None)
            if t is not None:
                self._sensor_seen.add(id(x))
                self.w.event('sensor', 'sensor %s active' % (getattr(x, 'name', '') or type(x).__name__),
                             time=t, increment=inc, sensor=type(x).__name__, name=getattr(x, 'name', ''))

    def after_step(self, s):
        r"""Write the rows, frames, events and status that are due (monitor interface)

        The first call starts the output if :meth:`start` was not called.

        Parameters
        ----------
        s : CrashSolver
            The solver, at the end of an increment.
        """
        if not self.started:
            self.start()
            return
        inc = s.inc
        if self.strength is not None:
            self.strength.after_step(s)
        if not s.device_time:
            d = s.__dict__['_dt']        # stable increment, before the end-time truncation
            if d < self.dt_min:
                self.dt_min = d
            if d > self.dt_max:
                self.dt_max = d
        self._sensor_events(s, not s.device_time or inc % self.dev_every == 0)
        if not self._short_seen and s.short_increment is not None:
            self._short_seen = True
            q = {k: v for k, v in s.short_increment.items() if k not in ('message', 'time', 'increment')}
            self.w.event('short_increment', s.short_increment['message'], level='warning', time=s.short_increment['time'],
                         increment=s.short_increment['increment'], **q)
        hist = self.hist_every and inc % self.hist_every == 0
        frame = self.fields_every and inc % self.fields_every == 0
        if (self.hist_dt or self.fields_dt) and (not s.device_time or inc % self.dev_every == 0):
            t = float(s.t)
            hist = hist or (self.hist_dt and t >= self._next_h * (1 - 1e-12))
            frame = frame or (self.fields_dt and t >= self._next_f * (1 - 1e-12))
            self._advance_marks(t)
        if hist:
            self.record_history()
        if frame and self.w.fields is not None:
            self.write_frame()
        if self.w.status_due():
            self._status()

    # -- outputs -------------------------------------------------------------------------------
    def _eroded_count(self):
        n = 0
        for b in self.s.model.blocks:
            a = getattr(b, 'active', None)
            if isinstance(a, torch.Tensor):
                n += int((~a.bool()).sum())
            elif a is not None:
                n += int(np.size(a) - np.count_nonzero(a))
        return n

    def _check_erosion(self, n):
        if n > self._eroded:
            s = self.s
            self.w.event('erosion', '%d elements eroded (+%d)' % (n, n - self._eroded), time=float(s.t),
                         increment=int(s.inc), eroded=n, new=n - self._eroded)
            self._eroded = n

    def record_history(self, extra=None):
        r"""Add a history row of the current state (default quantities, probes and ``extra``
        ``{name: value}``)

        Parameters
        ----------
        extra : dict, optional
            Additional scalars of the row, ``{name: value}``.

        Raises
        ------
        NotFiniteError
            The energies are not finite. The row is written; the exception ends the run (:meth:`fail`).
        """
        s, w = self.s, self.w
        E = dict(s.E)
        t, inc = float(s.t), int(s.inc)
        dt = float(s.dt_prev if inc else s.dt)
        dts = float(s.dt)                # stable increment (not truncated at the end time)
        if s.device_time:
            self.dt_min, self.dt_max = min(self.dt_min, dts), max(self.dt_max, dts)
        tot = E['ALLKE'] + E['ALLIE'] + E.get('ALLCT', 0.)
        if self._E0 is None:
            self._E0 = (tot, E['ALLWK'])
        den = self._E0[0] + E['ALLWK'] - self._E0[1]
        self._den_max = max(self._den_max, abs(den))
        err = tot / den - 1. if abs(den) > 1e-3 * self._den_max and den != 0 else float('nan')
        n_er = self._eroded_count()
        row = dict(time=t, increment=inc, dt=dt, wall_s=w.wall(), energy_error=err, eroded_elements=n_er)
        row.update({k: E.get(k, 0.) for k in _ENERGY})
        for p in self.probes:
            row[p.name] = p.fn(s)
        if self.quasi_static is not None:
            row.update(self.quasi_static.row(s, E))
        if extra:
            row.update(extra)
        w.history.append(row)
        self._last_hist_inc = inc
        self._last_err = err
        self._check_erosion(n_er)
        self._check_quality(t, inc, dts, E, err)
        check_energies(E, t, inc)                  # the row and an event are written; the run ends here
        return row

    def _check_quality(self, t, inc, dt, E, err):
        w = self.w
        if self.dt0 > 0 and dt < 0.5 ** self._dt_level * self.dt0 and inc > 0:
            while dt < 0.5 ** self._dt_level * self.dt0:
                self._dt_level += 1
            w.event('dt_drop', 'stable increment %.4g is below %.3g of the initial %.4g'
                    % (dt, 0.5 ** (self._dt_level - 1), self.dt0),
                    level='warning', time=t, increment=inc, dt=dt, dt_initial=self.dt0)
        if not self._nonfinite and not all(math.isfinite(v) for v in E.values()):
            self._nonfinite = True
            w.event('nonfinite', 'non-finite energies: %s' % {k: v for k, v in E.items() if not math.isfinite(v)},
                    level='error', time=t, increment=inc)
        for q in self.contact_work.look(self.s, E, t, inc):
            w.event('contact_energy', 'contact %s has given out energy: %.3g, %.3g of the energy of the model' % (q['contact'], q['energy'], q['share']),
                    level='warning', **q)
        if self.ee_event and math.isfinite(err) and abs(err) > self._ee_level:
            w.event('energy_error', 'energy balance error %.3g exceeds %.3g' % (err, self._ee_level), level='warning',
                    time=t, increment=inc, error=err)
            while abs(err) > self._ee_level:
                self._ee_level *= 2

    def write_frame(self):
        r"""Write a field frame of the current state"""
        from crashproof.explicit.vtk_out import cell_data
        s = self.s
        F = self.w.fields
        if F is None:
            return
        nd = {'U': s.u, 'V': s.v, 'ROT': s.th, 'A': s.a, 'RF': s.rf}
        node = {k: _np(nd[k]) for k in self.node_fields}
        cd = cell_data(s)
        keys = self.element_fields or (('active', 'thickness', 'S', 'Mises', 'PEEQ', 'EINT')
                                       + tuple(getattr(self, '_state_fields', ())))
        el = {k: (cd[k].astype(np.uint8) if k == 'active' else cd[k]) for k in keys}
        if self.strength is not None:
            el.update(self.strength.fields())
        if not all(np.isfinite(np.vdot(x, x)) for x in node.values()):
            check_energies(s.E, float(s.t), int(s.inc))        # read only now; before the frame, whose float32 have no use
        F.write_frame(float(s.t), int(s.inc), node, el)
        self._last_frame_inc = int(s.inc)
        n_er = int((cd['active'] == 0).sum())
        self._check_erosion(n_er)
        self.w.event('field_frame', 'frame %d' % (F.nf - 1), time=float(s.t), increment=int(s.inc), frame=F.nf - 1)

    def _status_dict(self):
        s = self.s
        return dict(time=float(s.t), t_end=s.model.T, increment=int(s.inc),
                    dt=float(s.dt_prev if s.inc else s.dt))

    def _status(self, force=False, state=None):
        s, w = self.s, self.w
        st = self._status_dict()
        n_er = self._eroded_count()
        self._check_erosion(n_er)
        nreb = self._rebuilds[0]
        if nreb > self._rebuilds_last:
            w.event('contact_rebuilds', '%d broad-phase rebuilds since the last status (%d in total)'
                    % (nreb - self._rebuilds_last, nreb), time=st['time'], increment=st['increment'],
                    new=nreb - self._rebuilds_last, total=nreb)
            self._rebuilds_last = nreb
        w.status(state=state, force=force, energies=dict(s.E), energy_error=getattr(self, '_last_err', None),
                 eroded_elements=n_er, contact_rebuilds=nreb, dt_min=self.dt_min, **st)
        self._last_status_args = dict(st)

    # -- end -----------------------------------------------------------------------------------
    def _summary_kw(self):
        s = self.s
        tot = float(s.mass.sum()) + sum(float(getattr(r, 'M', 0.)) for r in s.model.rigid)
        mu = self.mass_unscaled + sum(float(getattr(r, 'M', 0.)) for r in s.model.rigid)
        added = 0. if s.model.ams is not None else 100. * (tot - mu) / mu if mu else None
        mass = dict(total=tot, unscaled=mu, added_pct=added)
        eroded = dict(elements=self._eroded, total=self.n_elem,
                      fraction=self._eroded / self.n_elem if self.n_elem else None)
        dt = dict(initial=self.dt0, min=self.dt_min, max=self.dt_max, final=float(s.dt),
                  note='stable increments (before the end-time truncation)')
        if s.short_increment is not None:
            dt['short'] = dict(s.short_increment)
        out = dict(mass=mass, eroded=eroded, dt=dt)
        design = {}
        if self.strength is not None:
            design['strength'] = self.strength.summary()
        if self.quasi_static is not None and self.w.history.n:
            design['quasi_static'] = self.quasi_static.result(self.w.history.array, float(s.t),
                                                              None if s.model.ams is not None else added)
        if design:
            out['design'] = design
        return out

    def _stop_reason(self, items=()):
        for x in list(self.s.model.monitors) + list(items):
            if x is not self and getattr(x, 'stop', False):
                return getattr(x, 'reason', '') or type(x).__name__
        return None

    def close(self, state=None, stop_reason=None, items=(), final_row=None):
        r"""End of the run: last history row (``final_row``, default when rows are automatic)
        and frame, ``summary.json``, final status

        Parameters
        ----------
        state : str, optional
            Final state. Default ``'finished'`` when the end time was reached, else ``'stopped'``.
        stop_reason : str, optional
            Reason of the end. Default: that of the monitor or item that stopped the run.
        items : sequence
            Objects with ``stop`` and ``reason`` searched for the reason, besides the monitors.
        final_row : bool, optional
            Write a last history row. Default ``None``: when the rows are automatic.

        Returns
        -------
        dict
            The run summary (``summary.json``).
        """
        if self.closed:
            return self.w.summary
        self.closed = True
        s = self.s
        if final_row is None:
            final_row = bool(self.hist_dt or self.hist_every)
        try:
            self._sensor_events(s)
            if final_row and self._last_hist_inc != s.inc:
                self.record_history()
            if self.strength is not None and self.strength.last_increment != s.inc:
                self.strength.evaluate()
            if self.w.fields is not None and self._last_frame_inc != s.inc and \
                    (self.fields_at_end or self.fields_dt or self.fields_every):
                self.write_frame()
            if stop_reason is None:
                stop_reason = self._stop_reason(items)
            reached = float(s.t) >= s.model.T * (1 - 1e-9)
            if state is None:
                state = 'finished' if reached else 'stopped'
            if stop_reason:
                self.w.event('stop', stop_reason, time=float(s.t), increment=int(s.inc))
            elif reached:
                stop_reason = 'end time reached'
            self._status_extra()
            return self.w.finish(state=state, stop_reason=stop_reason, status=self._last_status_args,
                                 **self._summary_kw())
        except NotFiniteError as e:
            self.closed = False
            self.fail(e)
            raise
        finally:
            self._detach()

    def _status_extra(self):
        s = self.s
        self._last_status_args = dict(self._status_dict(), energies=dict(s.E),
                                      energy_error=getattr(self, '_last_err', None), eroded_elements=self._eroded,
                                      contact_rebuilds=self._rebuilds[0], dt_min=self.dt_min)

    def _detach(self):
        self._remove_hooks()
        if self in self.s.model.monitors:
            self.s.model.monitors.remove(self)

    def fail(self, exc):
        r"""Failure: ``error.json``, partial histories, ``summary.json`` with state ``failed``
        (``killed`` for a signal or Ctrl-C)

        Parameters
        ----------
        exc : BaseException
            The exception that ended the run.

        Returns
        -------
        dict or None
            The summary of the failed run; ``None`` when the output is already closed.
        """
        if self.closed:
            return None
        self.closed = True
        state = 'killed' if isinstance(exc, (_Killed, KeyboardInterrupt)) else 'failed'
        try:
            try:
                st = self._status_dict()
                if (self.hist_dt or self.hist_every) and self._last_hist_inc != self.s.inc:
                    self.record_history()
            except NotFiniteError:                 # the row is written
                pass
            except Exception:       # noqa: BLE001 - the state may be broken
                st = getattr(self, '_last_status_args', {})
            try:
                kw = self._summary_kw()
            except Exception:       # noqa: BLE001
                kw = {}
            return self.w.fail(exc, state=state, status=st, **kw)
        finally:
            self._detach()

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, et, ev, tb):
        if ev is None:
            self.close()
        else:
            self.fail(ev)
        return False

    def run(self, T=None, controls=None):
        r"""Run the solver to ``T`` (or with ``controls``) with the output; returns the summary

        Parameters
        ----------
        T : float, optional
            End time (default ``model.T``).
        controls : Controls, optional
            Step with it (this object is added to its items, after the others).

        Notes
        -----
        An exception (also SIGTERM and Ctrl-C) writes ``error.json`` and the summary of the
        failed run, then propagates.
        """
        self.attach = self.attach and controls is None
        try:
            self.start()
            if controls is not None:
                self.add_sensors(controls.items)
                if self not in controls.items:
                    controls.items.append(self)
                controls.run(T)
                return self.close(items=controls.items)
            self.s.run(T)
            return self.close()
        except BaseException as e:
            self.fail(e)
            raise
