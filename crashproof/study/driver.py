r"""
Study driver (:mod:`crashproof.study.driver`)
=============================================

:class:`Study` runs a model for a set of designs and keeps the results in a folder that a program
can read cheaply:

==================  ===================================================================
``study.json``      definition: builder or deck, parameters with their ranges, how the designs were made
                    (seed), responses, run options, code version, inputs with sha256
``status.json``     state of the study and number of designs per state, failures with their reasons
``designs.json``    the designs: number, parameters, hash of the inputs, run folder
``results.json``    one row per design: parameters, state, quality checks, responses, wall time
``study.h5``        the same tables as columns (``designs/<parameter>``, ``results/<response>``)
``runs/<design>/``  run folder of each design (:mod:`crashproof.results`) with ``design.json``
==================  ===================================================================

The name of a run folder ends with the hash of all inputs of its design. A study that is started again finds
the finished designs by this hash and leaves them alone; a design whose inputs changed gets a
new folder, so results of old and new inputs are never in one table.
"""
import copy
import glob
import hashlib
import importlib.util
import inspect
import json
import os
import re
import socket
import time
import traceback

import numpy as np

from crashproof.results import Run
from crashproof.results.writer import code_info, dumps, file_sha256, h5_file, json_safe, now_iso, write_json_atomic
from .analysis import fit_surface, main_effects, pareto_front
from .deck import write_decks
from .designs import bounds, make_designs
from .responses import CRUSH, evaluate, function_name, load_function

__all__ = ['Case', 'Study', 'SCHEMA_VERSION']

SCHEMA_VERSION = '1.0'
#: states of a design that are results (the others are run again by the next ``run``)
DONE = ('finished', 'stopped')
#: run options and their defaults
RUN = {'device': 'cpu', 'compiled': False, 'hist_dt': None, 'hist_every': None, 'fields_dt': None, 'fields_every': None,
       'fields_at_end': None, 'units': None, 'thresholds': None, 'float32_fields': False, 'probes': [], 'reader': {},
       'time_limit': None, 'batch_mode': 'auto'}
#: arguments of :class:`~crashproof.explicit.batch_models.BatchSolver` of each ``batch_mode``
BATCH_MODES = {'auto': {}, 'default': {'device_time': False}, 'device': {'device_time': True}, 'graph': {'device_time': True, 'cuda_graph': True}}
#: run options that do not change what a design is
_NOT_HASHED = ('time_limit', 'batch_mode')


class Case:
    r"""What a builder returns when the model alone is not enough

    Parameters
    ----------
    model : CrashModel
        The model of the design.
    probes : list of Probe
        Histories of the run (:func:`crashproof.explicit.agent_output.node_probe`).
    data : dict
        Numbers of the design that responses may use, e.g. ``{'mass': 0.3}`` for the mass of the absorber alone.
    output : dict
        Arguments of :class:`~crashproof.explicit.agent_output.AgentOutput` for this design; they replace the run options.
    """

    def __init__(self, model, probes=(), data=None, output=None):
        self.model, self.probes, self.data, self.output = model, list(probes), dict(data or {}), dict(output or {})


class _TimeLimit:
    r"""Monitor that stops a design after ``limit`` wall seconds"""

    restart_state = False

    def __init__(self, limit):
        self.t0, self.limit, self.stop, self.reason = time.time(), float(limit), False, ''

    def after_step(self, s):
        if time.time() - self.t0 > self.limit:
            self.stop, self.reason = True, 'time limit of %g s' % self.limit


def _sha(x):
    return hashlib.sha256(x.encode() if isinstance(x, str) else x).hexdigest()


def _read(path):
    for _ in range(3):
        try:
            with open(path) as f:
                return json.load(f)
        except FileNotFoundError:
            return None
        except ValueError:
            time.sleep(0.1)
    return None


def _alive(d):
    r"""Whether the process of a design in the state ``running`` may still be at work"""
    if d.get('host') == socket.gethostname():
        try:
            os.kill(int(d.get('pid') or 0) or 2 ** 30, 0)
        except ProcessLookupError:
            return False
        except (OSError, OverflowError):
            pass
    return True


class Study:
    r"""A parametric model, a set of designs and their responses

    Parameters
    ----------
    folder : str
        Folder of the study, made if needed.
    builder : callable or str, optional
        ``builder(**parameters)`` returns the :class:`~crashproof.explicit.model.CrashModel` of a design, built from new objects, or
        a :class:`Case`. For runs in several processes it must be a function at the top level of a file, or its name
        ``'file.py:function'`` or ``'module:function'``.
    parameters : dict
        Range of each parameter, ``(low, high)`` or a dict (:func:`~crashproof.study.designs.bounds`); a ``unit`` may be given.
    designs : dict or list of dict
        :func:`~crashproof.study.designs.make_designs`.
    deck : str or list of str, optional
        Instead of ``builder``: an Abaqus (``.inp``) or OpenRadioss (``_0000.rad``) deck with placeholders ``{name}``
        (:mod:`crashproof.study.deck`), followed by the files that it includes. The engine file next to an OpenRadioss starter
        is found without being listed.
    constants : dict, optional
        Further arguments of the builder (or placeholders of the deck), the same for all designs.
    responses : dict, optional
        ``{name: description}`` (:mod:`crashproof.study.responses`).
    crush : dict, optional
        ``{'force': history, 'displacement': history}`` and optionally ``component``, ``d_max``, ``mass``. All results of
        :func:`~crashproof.study.responses.crush_metrics` become responses.
    run : dict, optional
        Run options: ``device`` (``'cpu'``), ``compiled`` (compiled blocks, contacts and rigid bodies; False), ``time_limit`` (wall seconds per
        design; a design that needs more has failed), ``batch_mode`` (``'device'`` for the device-time mode of
        :class:`~crashproof.explicit.batch_models.BatchSolver` where the designs support it, ``'graph'`` with CUDA graphs, ``'default'`` for one
        time increment on the host; ``'auto'``, the default, is ``'device'`` on CUDA and ``'default'`` on the CPU), the options ``hist_dt``, ``hist_every``, ``fields_dt``, ``fields_every``, ``fields_at_end``, ``units`` (mass, length, time),
        ``thresholds`` and ``float32_fields`` of :class:`~crashproof.explicit.agent_output.AgentOutput`; for decks also ``reader`` (arguments of the
        deck reader) and ``probes``: a list of ``{'name', 'nodes' or 'nset', 'what', 'comp', 'reduce'}`` as
        :func:`~crashproof.explicit.agent_output.node_probe` (``nodes``: node numbers of the deck), or ``{'name', 'wall': i}`` for the force on
        the rigid wall `i`.
    inputs : list of str, optional
        Further files that the builder reads or imports. Their content enters the hash of the designs.
    base : str, optional
        Folder of the relative file names above. Default: the current one.

    Raises
    ------
    ValueError
        For a definition that is not complete or has unknown options.

    Notes
    -----
    **Hash of the inputs.** SHA-256 over the parameters and constants of the design, the run options (without ``time_limit`` and ``batch_mode``), the
    name and the source file of the builder or all deck files, and the files of ``inputs``. Modules that the builder
    imports are not found by themselves: list them in ``inputs``. The version of crashproof is not in the hash; it is kept per
    design, and ``status`` warns when a table mixes versions. The responses are not in it either: they are computed again
    from the stored histories when their description changes.

    **Failures.** A design that raises, or that reaches the time limit, has the state ``failed`` with its reason, and the
    study goes on. It is not run again unless asked (``retry_failed``). Designs that were killed (walltime of a batch job) are
    run again.
    """

    def __init__(self, folder, builder=None, parameters=None, designs=None, deck=None, constants=None, responses=None, crush=None,
                 run=None, inputs=None, base=None):
        self.folder = os.path.abspath(os.path.expanduser(folder))
        self.base = os.path.abspath(base or os.getcwd())
        ab = lambda p: os.path.abspath(os.path.join(self.base, os.path.expanduser(p)))
        if (builder is None) == (deck is None):
            raise ValueError('a study needs a builder or a deck')
        self._fn = builder if callable(builder) else None
        name = function_name(builder) if builder is not None else None
        if name and name.rpartition(':')[0].endswith('.py'):
            where, _, attr = name.rpartition(':')
            name = '%s:%s' % (ab(where), attr)
        self.builder = name
        self.deck = None if deck is None else [ab(p) for p in ([deck] if isinstance(deck, str) else deck)]
        if self.deck and self.deck[0].endswith('_0000.rad'):
            eng = self.deck[0].replace('_0000.rad', '_0001.rad')
            if eng not in self.deck and os.path.isfile(eng):
                self.deck.append(eng)
        self.parameters = {}
        for k, sp in (parameters or {}).items():
            lo, hi = bounds(sp)
            q = dict(sp) if isinstance(sp, dict) else {}
            if lo is not None:
                q.update(low=lo, high=hi)
            self.parameters[k] = q
        self.design_spec = designs if designs is not None else {'kind': 'factorial', 'levels': 2}
        self.designs = make_designs(self.parameters, self.design_spec, self.base)
        if not self.parameters:                               # a table without ranges: those of its values
            for k in self.designs[0]:
                v = [d[k] for d in self.designs]
                num = all(isinstance(x, (int, float)) for x in v)
                self.parameters[k] = {'values': sorted(set(map(str, v)))} if not num else \
                    {'low': min(v), 'high': max(v)} if min(v) < max(v) else {'values': [v[0]]}
        self.constants = dict(constants or {})
        if set(self.constants) & set(self.parameters):
            raise ValueError('constants that are also parameters: %s' % sorted(set(self.constants) & set(self.parameters)))
        self.crush = dict(crush) if crush else None
        self.responses = {k: {'crush': k} for k in CRUSH} if crush else {}
        for k, sp in (responses or {}).items():
            fn = sp if callable(sp) else sp.get('function')
            if fn is not None:
                n = function_name(fn)
                if n and n.rpartition(':')[0].endswith('.py'):
                    where, _, attr = n.rpartition(':')
                    n = '%s:%s' % (ab(where), attr)
                sp = dict({} if callable(sp) else sp, function=n or fn)
            if k in self.parameters:
                raise ValueError('%r is a parameter and a response' % k)
            self.responses[k] = dict(sp)
        bad = set(run or {}) - set(RUN)
        if bad:
            raise ValueError('unknown run options %s; there are %s' % (sorted(bad), ', '.join(RUN)))
        self.run_options = dict(copy.deepcopy(RUN), **(run or {}))
        if self.run_options['batch_mode'] not in BATCH_MODES:
            raise ValueError('batch_mode must be one of %s' % ', '.join(BATCH_MODES))
        if self.run_options['batch_mode'] == 'graph' and not str(self.run_options['device']).startswith('cuda'):
            raise ValueError("batch_mode 'graph' needs the device 'cuda'")
        self.inputs = [ab(p) for p in inputs or []]
        self._base_hash = self._resp_hash = None

    # -- definition --------------------------------------------------------------------------------
    @classmethod
    def from_file(cls, path, folder=None):
        r"""Study of a JSON file with the arguments of :class:`Study`

        Parameters
        ----------
        path : str
            The file. Relative file names in it start from its folder.
        folder : str, optional
            Folder of the study. Default: ``folder`` of the file, else the name of the file without ``.json``.

        Returns
        -------
        Study
        """
        with open(path) as f:
            d = json.load(f)
        base = os.path.dirname(os.path.abspath(path))
        own = d.pop('folder', None) or os.path.splitext(os.path.basename(path))[0] + '_study'
        unknown = set(d) - set(inspect.signature(cls).parameters)
        if unknown:
            raise ValueError('%s: unknown entries %s' % (path, sorted(unknown)))
        return cls(folder or os.path.join(base, own), base=base, **d)

    @classmethod
    def load(cls, folder):
        r"""Study of an existing study folder (``study.json``)

        Parameters
        ----------
        folder : str
            The folder.

        Returns
        -------
        Study
        """
        d = _read(os.path.join(folder, 'study.json'))
        if d is None:
            raise FileNotFoundError('%s: no study.json' % folder)
        q = d['definition']
        return cls(folder, **q)

    def _definition(self):
        fn = {k: v for k, v in self.responses.items() if not (self.crush and v == {'crush': k})}
        spec = self.design_spec
        if isinstance(spec, dict) and spec.get('kind') == 'table':
            spec = self.designs                                # the table as it was read
        return dict(builder=self.builder, deck=self.deck, parameters=self.parameters, designs=spec,
                    constants=self.constants, responses=fn, crush=self.crush, run=self.run_options, inputs=self.inputs, base=self.base)

    def p(self, *names):
        r"""Path in the study folder

        Parameters
        ----------
        *names : str
            Folder and file names.

        Returns
        -------
        str
        """
        return os.path.join(self.folder, *names)

    def _source(self):
        r"""Files that define the model, and a hash of the builder when it has no file"""
        if self.deck:
            return list(self.deck), ''
        if self.builder:
            where = self.builder.rpartition(':')[0]
            if where.endswith('.py'):
                return [where], ''
            sp = importlib.util.find_spec(where)
            return [sp.origin], ''
        try:
            return [], _sha(inspect.getsource(self._fn))
        except (OSError, TypeError):
            raise ValueError('the source of the builder is not available, so a change of it could not be seen: put it in a file') from None

    def _hash_base(self):
        if self._base_hash is None:
            files, src = self._source()
            opt = {k: v for k, v in self.run_options.items() if k not in _NOT_HASHED}
            self._base_hash = dumps(dict(
                files=[[os.path.basename(f), file_sha256(f)] for f in files + self.inputs], source=src,
                function=self.builder.rpartition(':')[2] if self.builder else None, constants=self.constants, run=opt))
        return self._base_hash

    def design_hash(self, i):
        r"""Hash of all inputs of a design (hex)

        Parameters
        ----------
        i : int
            Number of the design.

        Returns
        -------
        str
        """
        return _sha(self._hash_base() + dumps(sorted(self.designs[i].items())))

    def run_dir(self, i):
        r"""Run folder of a design: an existing one with its hash, whatever its number, or a new name

        Parameters
        ----------
        i : int
            Number of the design.

        Returns
        -------
        str
        """
        h = self.design_hash(i)[:10]
        old = sorted(glob.glob(glob.escape(self.p('runs')) + '/*-' + h))
        return old[0] if old else self.p('runs', '%04d-%s' % (i, h))

    def _responses_hash(self):
        if self._resp_hash is None:
            files = {}
            for sp in self.responses.values():
                fn = sp.get('function')
                if isinstance(fn, str):
                    w = fn.rpartition(':')[0]
                    w = w if w.endswith('.py') else importlib.util.find_spec(w).origin
                    files[w] = file_sha256(w)
                elif fn is not None:
                    files[fn.__name__] = _sha(inspect.getsource(fn))
            self._resp_hash = _sha(dumps([{k: {a: b for a, b in v.items() if not callable(b)} for k, v in self.responses.items()},
                                          self.crush, files]))
        return self._resp_hash

    def save(self):
        r"""Write ``study.json`` and ``designs.json``"""
        os.makedirs(self.p('runs'), exist_ok=True)
        files, _ = self._source()
        old = _read(self.p('study.json')) or {}
        kind = self.design_spec if isinstance(self.design_spec, dict) else {'kind': 'table'}
        write_json_atomic(self.p('study.json'), dict(
            schema_version=SCHEMA_VERSION, created=old.get('created') or now_iso(), updated=now_iso(), n_designs=len(self.designs),
            parameters=self.parameters, designs=dict(kind, n=len(self.designs)), responses=list(self.responses), code=code_info(),
            files=[dict(path=f, sha256=file_sha256(f)) for f in files + self.inputs],
            parallel=self.builder is not None or self.deck is not None, definition=self._definition()))
        write_json_atomic(self.p('designs.json'), dict(
            schema_version=SCHEMA_VERSION, parameters=list(self.parameters),
            rows=[dict(design=i, parameters=d, hash=self.design_hash(i), run=os.path.relpath(self.run_dir(i), self.folder))
                  for i, d in enumerate(self.designs)]))

    # -- one design ----------------------------------------------------------------------------------
    def build(self, i, folder=None):
        r"""Model of a design

        Parameters
        ----------
        i : int
            Number of the design.
        folder : str, optional
            Folder of the decks of the design. Default: ``input`` in its run folder.

        Returns
        -------
        Case
            The model, its probes and data.
        """
        par = dict(self.constants, **self.designs[i])
        if self.deck:
            case = self._build_deck(par, folder or os.path.join(self.run_dir(i), 'input'))
        else:
            fn = self._fn or load_function(self.builder, self.base)[0]
            m = fn(**par)
            case = m if isinstance(m, Case) else Case(m)
        if not hasattr(case.model, 'blocks'):
            raise TypeError('the builder must return a CrashModel or a Case, not %s' % type(case.model).__name__)
        return case

    def _build_deck(self, par, folder):
        from crashproof.explicit.agent_output import Probe, node_probe
        path = write_decks(self.deck, par, folder)
        opt = dict(self.run_options['reader'] or {})
        if path.lower().endswith('.rad'):
            from crashproof.explicit.from_radioss import model_from_radioss
            m = model_from_radioss(path, **opt)
            ids = np.asarray(m.radioss.deck.node_id)
        else:
            from crashproof.explicit.from_abaqus import model_from_abaqus
            m = model_from_abaqus(path, **opt)
            ids = None
        probes = []
        for q in self.run_options['probes'] or []:
            q = dict(q)
            name = q.pop('name')
            if 'wall' in q:
                w = m.walls[int(q['wall'])]
                probes.append(Probe(name, lambda s, w=w: float((w.fn + w.ft).norm()), 'force', 'force on rigid wall %s' % q['wall']))
                continue
            if 'nset' in q:
                sets = {k.upper(): v for k, v in m.node_groups.items()}
                if q['nset'].upper() not in sets:
                    raise KeyError('probe %s: no node set %s in the deck' % (name, q['nset']))
                nodes = sets[q.pop('nset').upper()]
            else:
                nodes = np.atleast_1d(q.pop('nodes'))
                if ids is None:
                    raise ValueError('probe %s: name a node set (nset) of an Abaqus deck' % name)
                at = {int(n): k for k, n in enumerate(ids)}
                nodes = [at[int(n)] for n in nodes]
            probes.append(node_probe(name, nodes, **q))
        return Case(m, probes)

    def _output_options(self, case):
        r = self.run_options
        opt = {k: r[k] for k in ('hist_dt', 'hist_every', 'fields_dt', 'fields_every', 'fields_at_end', 'units', 'thresholds', 'float32_fields')
               if r[k] is not None}
        opt.update(case.output)
        if isinstance(opt.get('units'), list):
            opt['units'] = tuple(opt['units'])
        return opt

    def _prepare(self, i):
        r"""Case of design ``i`` with compiled blocks and the time limit"""
        case = self.build(i)
        if self.run_options['compiled']:
            from crashproof.explicit.fused_contact import fuse_contacts
            from crashproof.explicit.fused_rigid import fuse_rigid
            from crashproof.explicit.fused_shell import fuse_model
            fuse_model(case.model)
            fuse_contacts(case.model)
            fuse_rigid(case.model)
        if self.run_options['time_limit']:
            case.model.monitors.append(_TimeLimit(self.run_options['time_limit']))
        return case

    @staticmethod
    def _masses(solver):
        r"""Masses of the element blocks at the start, before mass scaling"""
        import torch
        out = {'mass_block%d' % j: float(b.masses(torch.ones_like(b.stable_dt()))[0].sum()) for j, b in enumerate(solver.model.blocks)}
        return dict(out, mass=float(sum(out.values())))

    def _begin(self, i, **extra):
        d = self.run_dir(i)
        os.makedirs(d, exist_ok=True)
        rec = dict(design=i, parameters=self.designs[i], hash=self.design_hash(i), state='running', host=socket.gethostname(),
                   pid=os.getpid(), started=now_iso(), code=code_info(), **extra)
        write_json_atomic(os.path.join(d, 'design.json'), rec)
        return d, rec

    def _end(self, i, rec, state, reason='', error=None, summary=None, data=None):
        d = self.run_dir(i)
        os.makedirs(d, exist_ok=True)
        rec.update(state=state, reason=reason, finished=now_iso(), data=data or {})
        if summary:
            rec.setdefault('wall_s', summary.get('wall_s'))
            rec.update(checks_passed=summary.get('checks_passed'), failed_checks=[c['name'] for c in summary.get('checks') or [] if c.get('passed') is False])
        if error is not None:
            rec['error'] = dict(type=type(error).__name__, message=str(error)[:2000],
                                traceback=''.join(traceback.format_exception(type(error), error, error.__traceback__))[-4000:])
        self._respond(d, rec)
        write_json_atomic(os.path.join(d, 'design.json'), rec)
        return rec

    def _respond(self, d, rec):
        r"""Responses of a design from its run folder, into ``rec``"""
        rec['responses_hash'] = self._responses_hash()
        if rec['state'] in DONE:
            v, u, e = evaluate(self.responses, Run(d), dict(self.constants, **rec['parameters']), rec.get('data') or {}, self.crush, self.base)
        else:
            v, u, e = {k: None for k in self.responses}, {}, {}
        rec.update(responses=v, response_units=u, response_errors=e)

    @staticmethod
    def _limit_hit(model):
        return next((x.reason for x in model.monitors if isinstance(x, _TimeLimit) and x.stop), None)

    def run_design(self, i):
        r"""Run one design in this process and record its result

        Parameters
        ----------
        i : int
            Number of the design.

        Returns
        -------
        dict
            Content of its ``design.json``: ``state`` (``finished``, ``stopped``, ``failed``), ``reason``, ``responses``, ``checks_passed``,
            ``wall_s``, ``error``, ... An exception of the design is recorded, not raised.
        """
        from crashproof.explicit.agent_output import AgentOutput
        from crashproof.explicit.from_radioss import solver_from_radioss
        t0 = time.time()
        d, rec = self._begin(i)
        data, summary = {}, None
        try:
            case = self._prepare(i)
            s = solver_from_radioss(case.model, device=self.run_options['device'])
            data = dict(self._masses(s), **case.data)
            out = AgentOutput(s, d, probes=case.probes, overwrite=True, run_info=dict(design=i, parameters=self.designs[i]),
                              **self._output_options(case))
            summary = out.run()
            hit = self._limit_hit(case.model)
            rec['wall_s'] = time.time() - t0
            if hit:
                return self._end(i, rec, 'failed', hit, summary=summary, data=data)
            return self._end(i, rec, summary['state'], summary.get('stop_reason') or '', summary=summary, data=data)
        except Exception as e:  # noqa: BLE001 - recorded; the study goes on
            return self._end(i, rec, 'failed', '%s: %s' % (type(e).__name__, str(e)[:500]), e, summary, data)
        except BaseException as e:
            self._end(i, rec, 'killed', '%s: %s' % (type(e).__name__, e), e, summary, data)
            raise

    def run_batch(self, designs):
        r"""Run several designs as one batch (:class:`~crashproof.explicit.batch_models.BatchSolver`) in this process

        Parameters
        ----------
        designs : list of int
            Numbers of the designs. Designs that cannot be in one batch are run one after the other.

        Returns
        -------
        list of dict
            As :meth:`run_design`.
        """
        from crashproof.explicit.batch_models import BatchSolver, why_not
        if len(designs) == 1:
            return [self.run_design(designs[0])]
        cases, recs, out, t0 = {}, {}, {}, time.time()
        for i in designs:                                      # a design that cannot be built does not stop the others
            _, recs[i] = self._begin(i)
            try:
                cases[i] = self._prepare(i)
            except Exception as e:  # noqa: BLE001
                out[i] = self._end(i, recs[i], 'failed', '%s: %s' % (type(e).__name__, str(e)[:500]), e)
        ids, mode, note = list(cases), self.run_options['batch_mode'], ''
        try:
            models = [cases[i].model for i in ids]
            if mode == 'auto':                                 # the choice of BatchSolver, which is recorded
                mode = 'device' if str(self.run_options['device']).startswith('cuda') and not why_not(models, device_time=True) else 'default'
            bad = why_not(models, device_time=mode != 'default') if len(ids) > 1 else ['one design left']
            if bad and len(ids) > 1 and mode != 'default':     # the default mode supports more
                note, mode = 'batch in the default mode: ' + '; '.join(bad)[:500], 'default'
                bad = why_not(models)
            s = None if bad else BatchSolver(models, device=self.run_options['device'], names=ids, **BATCH_MODES[mode])
        except Exception as e:  # noqa: BLE001 - found out by the runs alone
            s, bad = None, ['%s: %s' % (type(e).__name__, e)]
        if s is None:
            for i in ids:
                out[i] = self.run_design(i)
                if len(designs) > 1:
                    out[i]['note'] = 'not in a batch: ' + '; '.join(bad)[:500]
                    write_json_atomic(os.path.join(self.run_dir(i), 'design.json'), out[i])
            return [out[i] for i in designs]
        try:
            data = {}
            for v, i in zip(s.views, ids):
                data[i] = dict(self._masses(v), **cases[i].data)
                recs[i].update(batch=ids, batch_mode=mode, **({'note': note} if note else {}))
                s.output(v.index, self.run_dir(i), probes=cases[i].probes, overwrite=True,
                         run_info=dict(design=i, parameters=self.designs[i]), **self._output_options(cases[i]))
            sums = s.run_outputs()
        except BaseException as e:
            state = 'failed' if isinstance(e, Exception) else 'killed'
            for i in ids:
                out[i] = self._end(i, recs[i], state, '%s: %s' % (type(e).__name__, str(e)[:500]), e)
            if state == 'killed':
                raise
            return [out[i] for i in designs]
        for v, i, q in zip(s.views, ids, sums):
            recs[i]['wall_s'] = (time.time() - t0) / len(ids)      # share of the batch
            hit = self._limit_hit(cases[i].model)
            state = 'failed' if hit or v.state == 'failed' else q['state']
            out[i] = self._end(i, recs[i], state, hit or v.reason or q.get('stop_reason') or '', v.error, q, data[i])
        return [out[i] for i in designs]

    # -- all designs -----------------------------------------------------------------------------------
    def _record(self, i):
        r"""``design.json`` of a design with its present state"""
        d = self.run_dir(i)
        rec = _read(os.path.join(d, 'design.json'))
        if rec is None or rec.get('hash') != self.design_hash(i):
            return dict(design=i, parameters=self.designs[i], hash=self.design_hash(i), state='pending')
        rec['design'] = i
        if rec['state'] == 'running':
            st = Run(d).state if os.path.exists(os.path.join(d, 'status.json')) else None
            if not _alive(rec) or st == 'stale':
                rec.update(state='killed', reason='the process ended without a result')
        return rec

    def pending(self, retry_failed=False):
        r"""Designs without a result, in their order

        Parameters
        ----------
        retry_failed : bool
            Also the failed ones. Default False.

        Returns
        -------
        list of int
        """
        skip = DONE + ('running',) + (() if retry_failed else ('failed',))
        return [i for i in range(len(self.designs)) if self._record(i)['state'] not in skip]

    def run(self, processes=1, threads=None, batch=1, retry_failed=False, designs=None, progress=None):
        r"""Run all designs that have no result yet

        Parameters
        ----------
        processes : int
            Number of processes on this node. Default 1: in this process.
        threads : int, optional
            Threads of each process. Default: as set for this process, or 1 with several processes.
        batch : int
            Number of designs that a process solves together (:meth:`run_batch`). Default 1.
        retry_failed : bool
            Run the failed designs again. Default False.
        designs : list of int, optional
            Run only these.
        progress : callable, optional
            Called with the ``design.json`` content of each design that ended.

        Returns
        -------
        dict
            The status (:meth:`status`).
        """
        self.save()
        todo = [i for i in self.pending(retry_failed) if designs is None or i in designs]
        groups = [todo[k:k + max(1, int(batch))] for k in range(0, len(todo), max(1, int(batch)))]
        self.collect()

        def ended(recs):
            self.collect()
            for r in recs:
                if progress is not None:
                    progress(r)
        if processes > 1 and groups:
            from .execute import run_processes
            run_processes(self, groups, processes, threads or 1, ended)
        else:
            if threads:
                import torch
                torch.set_num_threads(int(threads))
            for g in groups:
                ended(self.run_batch(g))
        return self.collect()

    # -- tables ----------------------------------------------------------------------------------------
    def collect(self):
        r"""Write ``results.json``, ``study.h5`` and ``status.json`` from the run folders

        Returns
        -------
        dict
            The status: ``state`` (``finished`` when no design is pending or running, else ``running`` or ``incomplete``), ``counts`` per
            state, ``failed`` (design, reason), ``checks_failed`` (designs), ``response_errors``, ``warnings``, ``mean_wall_s``.

        Notes
        -----
        Responses whose description changed since the run are computed again here.
        """
        rows, units, errors, fail, vers = [], {}, [], [], set()
        for i in range(len(self.designs)):
            rec = self._record(i)
            if rec['state'] in DONE and rec.get('responses_hash') != self._responses_hash():
                self._respond(self.run_dir(i), rec)
                write_json_atomic(os.path.join(self.run_dir(i), 'design.json'), rec)
            resp = rec.get('responses') or {}
            rows.append(dict(design=i, state=rec['state'], checks_passed=rec.get('checks_passed'), **dict(
                rec['parameters'], **{k: resp.get(k) for k in list(self.responses) + [k for k in resp if k not in self.responses]
                                      if not (k in self.responses and k not in resp and rec['state'] in DONE)}),
                wall_s=rec.get('wall_s'), reason=rec.get('reason', ''), run=os.path.relpath(self.run_dir(i), self.folder)))
            units.update(rec.get('response_units') or {})
            errors += [dict(design=i, response=k, message=m) for k, m in (rec.get('response_errors') or {}).items()]
            if rec['state'] == 'failed':
                fail.append(dict(design=i, reason=rec.get('reason', '')))
            if rec['state'] in DONE:
                c = rec.get('code') or {}
                vers.add('%s%s' % (str(c.get('git_commit') or c.get('version'))[:10], ' (modified)' if c.get('git_dirty') else ''))
        counts = {k: sum(r['state'] == k for r in rows) for k in ('finished', 'stopped', 'failed', 'running', 'killed', 'pending')}
        warn = []
        if len(vers) > 1:
            warn.append('the results come from different versions of crashproof: %s' % ', '.join(sorted(vers)))
        known = {os.path.basename(self.run_dir(i)) for i in range(len(self.designs))}
        old = sorted(set(os.listdir(self.p('runs'))) - known) if os.path.isdir(self.p('runs')) else []
        if old:
            warn.append('%d run folders of earlier inputs are not in the tables' % len(old))
        wall = [r['wall_s'] for r in rows if r['wall_s'] and r['state'] in DONE]
        state = 'finished' if not (counts['pending'] or counts['killed'] or counts['running']) else 'running' if counts['running'] else 'incomplete'
        st = dict(schema_version=SCHEMA_VERSION, state=state, n_designs=len(rows), counts=counts, failed=fail,
                  checks_failed=[r['design'] for r in rows if r['checks_passed'] is False and r['state'] in DONE], response_errors=errors,
                  warnings=warn, mean_wall_s=float(np.mean(wall)) if wall else None, updated_at=now_iso())
        names = list(dict.fromkeys(k for r in rows for k in r if k not in ('design', 'state', 'checks_passed', 'wall_s', 'reason', 'run')
                                   and k not in self.parameters))
        self._rows = json_safe(rows)
        os.makedirs(self.folder, exist_ok=True)
        write_json_atomic(self.p('results.json'), dict(schema_version=SCHEMA_VERSION, parameters=list(self.parameters), responses=names,
                                                       units=dict({k: q['unit'] for k, q in self.parameters.items() if q.get('unit')}, **units),
                                                       rows=rows))
        self._write_h5(rows, names, units)
        write_json_atomic(self.p('status.json'), st)
        return st

    def _write_h5(self, rows, names, units):
        try:
            import h5py
        except ImportError:
            return
        tmp = self.p('.study.%s.%d.h5' % (socket.gethostname(), os.getpid()))
        with h5_file(tmp, 'w') as f:
            f.attrs['schema_version'] = SCHEMA_VERSION

            def put(name, v, unit=''):
                if all(x is None or isinstance(x, (int, float)) for x in v):
                    f[name] = np.array([np.nan if x is None else x for x in v], float)
                else:
                    f.create_dataset(name, data=[str(x) for x in v], dtype=h5py.string_dtype())
                f[name].attrs['units'] = unit
            for k, q in self.parameters.items():
                put('designs/' + k, [r.get(k) for r in rows], q.get('unit', ''))
            for k in names + ['checks_passed', 'wall_s', 'state']:
                put('results/' + k, [r.get(k) for r in rows], units.get(k, ''))
        os.replace(tmp, self.p('study.h5'))

    def status(self):
        r"""The present status, see :meth:`collect`"""
        return self.collect()

    def table(self, done=False, checked=False):
        r"""Rows of the results table

        Parameters
        ----------
        done : bool
            Only the designs with a result. Default False.
        checked : bool
            Only those that passed the quality checks of their run. Default False.

        Returns
        -------
        list of dict
            ``design``, ``state``, ``checks_passed``, the parameters, the responses, ``wall_s``, ``reason``, ``run``.
        """
        self.collect()
        return [r for r in self._rows if (not (done or checked) or r['state'] in DONE) and (not checked or r['checks_passed'] is not False)]

    def best(self, by, maximize=False, where=(), n=1, checked=True):
        r"""Best designs under constraints

        Parameters
        ----------
        by : str
            Response (or parameter) to compare.
        maximize : bool
            Largest first. Default False: smallest first.
        where : sequence of str
            Constraints such as ``'peak_force <= 5e4'`` (``<``, ``<=``, ``>``, ``>=``, ``==``); all must hold.
        n : int
            Number of designs. Default 1.
        checked : bool
            Leave out designs whose run failed a quality check (energy balance, hourglass energy, ...). Default ``True``.

        Returns
        -------
        list of dict
            Rows of :meth:`table`; empty when no design fulfils the constraints.
        """
        rows = self.table(done=True, checked=checked)
        test = {'<': np.less, '<=': np.less_equal, '>': np.greater, '>=': np.greater_equal, '==': np.equal}

        def value(r, k):
            if k not in r:
                raise KeyError('no column %r; there are %s' % (k, ', '.join(r)))
            return r[k]
        for w in where:
            m = re.match(r'^\s*(\w+)\s*(<=|>=|==|<|>)\s*(\S+)\s*$', w)
            if not m:
                raise ValueError("a constraint is written as 'name <= number', not %r" % w)
            k, op, x = m.group(1), test[m.group(2)], float(m.group(3))
            rows = [r for r in rows if value(r, k) is not None and op(value(r, k), x)]
        rows = [r for r in rows if value(r, by) is not None]
        return sorted(rows, key=lambda r: -r[by] if maximize else r[by])[:n]

    def arrays(self, *responses, checked=True):
        r"""Parameters and responses of the designs with a result, as arrays

        Parameters
        ----------
        *responses : str
            Names of the responses.
        checked : bool
            Leave out designs whose run failed a quality check. Default ``True``.

        Returns
        -------
        design : (n,) int ndarray
            Numbers of the designs.
        X : (n, d) ndarray
            The parameters that are numbers and change.
        Y : (n, m) ndarray
            The responses.
        names : list of str
            Names of the columns of ``X``.

        Raises
        ------
        KeyError
            For an unknown response.
        """
        rows = self.table(done=True, checked=checked)
        for k in responses:
            if not any(k in r for r in rows):
                raise KeyError('no response %r%s' % (k, '; there are %s' % ', '.join(self.responses) if rows else ' (no design has a result)'))
        rows = [r for r in rows if all(r.get(k) is not None for k in responses)]
        num = [k for k in self.parameters if all(isinstance(r[k], (int, float)) for r in rows) and len({r[k] for r in rows}) > 1]
        return (np.array([r['design'] for r in rows], int), np.array([[r[k] for k in num] for r in rows], float).reshape(len(rows), len(num)),
                np.array([[r[k] for k in responses] for r in rows], float).reshape(len(rows), len(responses)), num)

    def effects(self, response, checked=True):
        r"""Main effects of the parameters on a response (:func:`~crashproof.study.analysis.main_effects`)

        Parameters
        ----------
        response : str
            Name of the response.
        checked : bool
            As :meth:`arrays`.

        Returns
        -------
        dict
        """
        _, X, Y, names = self.arrays(response, checked=checked)
        return dict(main_effects(X, Y[:, 0], names), response=response)

    def surface(self, response, order='auto', checked=True):
        r"""Response surface (:func:`~crashproof.study.analysis.fit_surface`)

        Parameters
        ----------
        response : str
            Name of the response.
        order : str
            Terms of the polynomial. Default ``'auto'``.
        checked : bool
            As :meth:`arrays`.

        Returns
        -------
        ResponseSurface
        """
        _, X, Y, names = self.arrays(response, checked=checked)
        return fit_surface(X, Y[:, 0], names, order)

    def pareto(self, objectives, checked=True):
        r"""Designs on the Pareto front (:func:`~crashproof.study.analysis.pareto_front`)

        Parameters
        ----------
        objectives : dict
            ``{response: 'min' or 'max'}``, two or more.
        checked : bool
            As :meth:`arrays`.

        Returns
        -------
        list of dict
            Rows of :meth:`table`, sorted by the first response.
        """
        if len(objectives) < 2:
            raise ValueError('a Pareto front needs two or more responses')
        keys = list(objectives)
        idx, _, Y, _ = self.arrays(*keys, checked=checked)
        on = set(idx[pareto_front(Y, [objectives[k] for k in keys])].tolist()) if len(idx) else set()
        return sorted((r for r in self._rows if r['design'] in on), key=lambda r: r[keys[0]])
