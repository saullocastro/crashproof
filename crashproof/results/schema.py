r"""
Schema of the run folder (:mod:`crashproof.results.schema`)
===========================================================

:data:`SCHEMA` describes every file of a crashproof run folder and its keys (type, units,
meaning). It is written into each run folder as ``schema.json`` (so a folder explains itself)
and used by :func:`validate`, which checks a folder against it. Units: a key with
``"dimension"`` has the unit that this dimension has in ``manifest.json["units"]["units"]``;
HDF5 datasets carry ``units`` and ``dimension`` attributes.

Key names are stable within a ``schema_version`` (major version changes only remove or rename
keys; new keys may appear in a minor version).
"""
import json
import os

SCHEMA_VERSION = '1.0'

_T = 'time'
SCHEMA = {
    'schema_version': SCHEMA_VERSION,
    'description': 'Run folder of the crashproof explicit solver, for AI agents and scripts. Small structured '
                   'data in JSON (no NaN: null, listed in "notes"), arrays in HDF5 (gzip, shuffle, chunked; '
                   'attributes units, dimension, description).',
    'reading_order': ['status.json (alive? how far?)', 'summary.json (results, checks; at the end)',
                      'error.json (on failure)', 'manifest.json (what was run)',
                      'events.jsonl (what happened)', 'history.h5, fields.h5 (arrays)'],
    'staleness': 'A run whose status.json state is "running" and whose updated_at is older than about '
                 '3 x update_every_s (+ the time of one increment) has died without writing its end '
                 '(killed with SIGKILL, out of memory, node failure); crashproof.results reports it as '
                 'state "stale".',
    'files': {
        'manifest.json': {
            'format': 'json', 'written': 'once, at the start (before the first increment)',
            'keys': {
                'schema_version': {'type': 'str'},
                'kind': {'type': 'str', 'description': '"crashproof-run"'},
                'created_at': {'type': 'str', 'description': 'UTC ISO 8601'},
                'run_dir': {'type': 'str'},
                'code': {'type': 'dict', 'description': 'version, path, git_commit, git_branch, git_dirty of crashproof'},
                'environment': {'type': 'dict', 'description': 'host, pid, cwd, argv, python, job_id, '
                                                                'omp_num_threads, versions {numpy, torch, h5py}'},
                'inputs': {'type': 'list', 'description': 'input files: [{path, sha256, bytes}]'},
                'units': {'type': 'dict', 'description': 'system {mass, length, time, declared}; units {dimension: '
                                                          'unit} ("model" when not declared)'},
                'model': {'type': 'dict', 'description': 'model summary: n_nodes, n_elements, element_counts '
                                                          '{type: n}, blocks [{index, type, element, n_elements, '
                                                          'part_id, part_title, material, material_id}], parts, '
                                                          'materials, n_rigid_bodies, contacts, ... (solver-specific)'},
                'solver': {'type': 'dict', 'description': 'solver class and settings: device, device_name, precision, '
                                                           'dtype, dt_factor, dt_initial, mass_scaling {kind, ...}, '
                                                           'hg_visc_energy (end, trapezoid, mixed; null without '
                                                           '4-node shells), ...'},
                'run': {'type': 'dict', 'description': 'run settings: t_end, output intervals, options'},
                'output': {'type': 'dict', 'description': 'status_every_s, arrays, float32_fields'},
            }},
        'status.json': {
            'format': 'json', 'written': 'rewritten atomically (rename) at most every update_every_s seconds, '
                                         'and at the end',
            'keys': {
                'schema_version': {'type': 'str'},
                'state': {'type': 'str', 'description': 'starting | running | finished | stopped (stop criterion '
                                                         'or sensor) | failed (exception) | killed (signal)'},
                'stop_reason': {'type': 'str|null', 'description': 'at the end'},
                'updated_at': {'type': 'str', 'description': 'UTC ISO 8601 of this write'},
                'update_every_s': {'type': 'float', 'dimension': 'wall_time'},
                'pid': {'type': 'int'}, 'host': {'type': 'str'}, 'job_id': {'type': 'str|null'},
                'started_at': {'type': 'str'},
                'wall_s': {'type': 'float', 'dimension': 'wall_time', 'description': 'since the start of the output'},
                'time': {'type': 'float|null', 'dimension': _T, 'description': 'simulated time'},
                't_end': {'type': 'float|null', 'dimension': _T},
                'progress': {'type': 'float|null', 'description': 'time / t_end'},
                'increment': {'type': 'int|null'},
                'dt': {'type': 'float|null', 'dimension': _T, 'description': 'last time increment'},
                'ms_per_increment': {'type': 'float|null', 'description': 'wall ms per increment since the first '
                                                                           'increment (setup excluded)'},
                'ms_per_increment_recent': {'type': 'float|null', 'description': 'since the previous status'},
                'eta_s': {'type': 'float|null', 'dimension': 'wall_time',
                          'description': 'estimated wall seconds to t_end (recent simulated-time rate)'},
                'energies': {'type': 'dict', 'dimension': 'energy', 'description': 'ALLKE, ALLIE, ALLHG, ALLWK, '
                                                                                   'ALLCT, ALLDMD, ALLPD, ALLCD (solver-specific set)'},
                'energy_error': {'type': 'float|null', 'description': 'energy balance error (see summary)', 'optional': True},
                'eroded_elements': {'type': 'int|null', 'optional': True},
                'history_rows': {'type': 'int'}, 'history_rows_in_file': {'type': 'int'},
                'field_frames': {'type': 'int'},
                'events': {'type': 'dict', 'description': 'counts per level: info, warning, error, total'},
                'last_warnings': {'type': 'list', 'description': 'last 5 warning/error events "type: message"'},
            }},
        'events.jsonl': {
            'format': 'json lines (one object per line, append-only)',
            'keys': {
                'wall_s': {'type': 'float', 'dimension': 'wall_time'},
                'at': {'type': 'str', 'description': 'UTC ISO 8601'},
                'type': {'type': 'str', 'description': 'run_start | run_end | warning | erosion | sensor | stop | '
                                                        'contact_rebuilds | dt_drop | short_increment | nonfinite | energy_error | contact_energy | '
                                                        'field_frame | error | note'},
                'level': {'type': 'str', 'description': 'info | warning | error'},
                'message': {'type': 'str'},
                'time': {'type': 'float|null', 'dimension': _T},
                'increment': {'type': 'int|null'},
                'data': {'type': 'dict', 'optional': True, 'description': 'type-specific values'},
            }},
        'summary.json': {
            'format': 'json', 'written': 'at the end (also after a failure, with state failed)',
            'keys': {
                'schema_version': {'type': 'str'},
                'state': {'type': 'str'}, 'stop_reason': {'type': 'str|null'},
                'started_at': {'type': 'str'}, 'finished_at': {'type': 'str'},
                'time': {'type': 'dict', 'dimension': _T, 'description': 'final, end, reached (bool)'},
                'increments': {'type': 'int|null'},
                'wall_s': {'type': 'float', 'dimension': 'wall_time'},
                'setup_s': {'type': 'float|null', 'dimension': 'wall_time'},
                'ms_per_increment': {'type': 'float|null'},
                'dt': {'type': 'dict', 'dimension': _T, 'description': 'initial, min, max, final increment'},
                'mass': {'type': 'dict', 'dimension': 'mass',
                         'description': 'total, unscaled (before mass scaling), added_pct (%)'},
                'eroded': {'type': 'dict', 'description': 'elements (count), total, fraction'},
                'energy': {'type': 'dict', 'dimension': 'energy',
                           'description': '{group: {energies_final, energy_balance, ratios}} (group "model" for '
                                          'one model; one per coupon in a batch)'},
                'energy_balance': {'type': 'dict', 'description': 'error_final, error_max_abs: e = (Ek + Ei + Ec + Ev) / '
                                   '(Ek0 + Ei0 + Ec0 + Ev0 + W - W0) - 1 (OpenRadioss /STOP definition; Ev = ALLVD '
                                   'when reported apart, coupon solver), rows with the '
                                   'denominator below 1e-3 of its maximum skipped; worst over the groups'},
                'ratios': {'type': 'dict', 'description': 'hourglass_internal_max/final (ALLHG/ALLIE), '
                           'kinetic_internal_max/final (ALLKE/ALLIE), rows with ALLIE > 1 % of its maximum'},
                'metrics': {'type': 'dict', 'description': '{quantity: {units, final, min, max, peak (signed value '
                            'of largest magnitude), t_peak, n, n_nonfinite}} for the key histories; vector '
                            'quantities: {units, values: [per component]}'},
                'checks': {'type': 'list', 'description': '[{name, value, comparison, threshold, passed '
                           '(true/false/null = informational), severity (error|warning|info), description}]'},
                'checks_passed': {'type': 'bool', 'description': 'no error/warning check failed'},
                'strength': {'type': 'dict', 'optional': True, 'description': 'strength assessment (AgentOutput(strength=...)): '
                             'min_rf (smallest reserve factor RF = load factor at which a criterion is met under proportional '
                             'stresses; null above 1000), min_ms (margin of safety RF - 1), required_rf, passed, n_eroded, '
                             'n_nonfinite, evaluations, wall_s, ms_per_evaluation, labels (criterion and mode of each number in '
                             'element/RF_mode), parts [{part, title, block, n_elements, min_rf, ms, element (row in the block), '
                             'element_id, ply (0 at the bottom), point, ip, interface (k: transverse shear between the plies k and k + 1 governs, '
                             'else null), zeta (its position / thickness, -0.5 to 0.5), criterion, mode, time, n_below, n_eroded, '
                             'n_nonfinite}] worst first, not_assessed [{block, part, material, n_elements, check (in-plane | '
                             'interlaminar | core_shear), reason}]: checks that were not made, notes'},
                'quasi_static': {'type': 'dict', 'optional': True, 'description': 'quasi-static assessment '
                                 '(AgentOutput(quasi_static=...)): verdict (quasi-static | not quasi-static | not assessed), '
                                 'passed, failed, not_evaluated, criteria [{name, value, comparison, limit, passed, '
                                 'description}], recommendation (text), slower_factor and faster_factor (on the loading time), '
                                 'smooth_amplitude, less_mass_scaling, loading_time, period (of the lowest mode), startup_time, '
                                 'notes, modes (frequencies, when computed)'},
                'events': {'type': 'dict'},
                'files': {'type': 'dict', 'description': '{file: bytes}'},
                'notes': {'type': 'list', 'optional': True, 'description': 'non-finite values written as null'},
            }},
        'error.json': {
            'format': 'json', 'written': 'only on failure',
            'keys': {
                'schema_version': {'type': 'str'}, 'state': {'type': 'str'}, 'at': {'type': 'str'},
                'type': {'type': 'str', 'description': 'exception class'}, 'module': {'type': 'str'},
                'message': {'type': 'str'}, 'traceback': {'type': 'str', 'description': 'last 20000 characters'},
                'context': {'type': 'dict', 'description': 'time, increment, dt, wall_s, last_warnings, ...'},
            }},
        'history.h5': {
            'format': 'hdf5',
            'description': 'one dataset per quantity, shape (n_rows,) or (n_rows, k), rows in time; all '
                           'datasets have n_rows rows; attributes units, dimension, description, key, title; '
                           'file attributes schema_version, n_rows, complete (0 while running), columns (JSON list '
                           'of the dataset paths). Batch runs prefix the quantities with "<coupon>/".',
            'quantities': {
                'time': {'dimension': _T}, 'increment': {'dimension': 'count'},
                'dt': {'dimension': _T, 'description': 'last time increment'},
                'wall_s': {'dimension': 'wall_time'},
                'ALLKE': {'dimension': 'energy', 'description': 'kinetic energy'},
                'ALLIE': {'dimension': 'energy', 'description': 'internal energy incl. hourglass'},
                'ALLHG': {'dimension': 'energy', 'description': 'hourglass energy'},
                'ALLWK': {'dimension': 'energy', 'description': 'external work incl. reactions'},
                'ALLCT': {'dimension': 'energy', 'description': 'contact energy'},
                'ALLPD': {'dimension': 'energy', 'description': 'plastic dissipation (coupon runs before 2026-12-23: '
                                                                 'plastic and damage dissipation)'},
                'ALLDMD': {'dimension': 'energy', 'description': 'energy dissipated by damage'},
                'ALLCD': {'dimension': 'energy', 'description': 'energy dissipated by viscoelasticity (general solver, '
                                                                 'as the Abaqus creep dissipation ALLCD)'},
                'ALLSE': {'dimension': 'energy', 'description': 'ALLIE - ALLPD - ALLDMD (coupon)'},
                'ALLVD': {'dimension': 'energy', 'description': 'viscous dissipation (coupon)'},
                'energy_error': {'dimension': 'ratio', 'description': 'energy balance error (summary definition)'},
                'eroded_elements': {'dimension': 'count'},
                'mass': {'dimension': 'mass', 'description': 'total mass (with mass scaling)'},
                'QS_KE': {'dimension': 'energy', 'description': 'kinetic energy without the rigid bodies (quasi_static)'},
                'QS_applied': {'dimension': 'force', 'description': 'applied force: sum of the magnitudes of the nodal loads and '
                                                                    'of the resultants of the driven groups (quasi_static)'},
                'QS_reaction': {'dimension': 'force', 'description': 'resultant of supports and rigid walls, 3 components '
                                                                     '(quasi_static)'},
                'QS_resultant': {'dimension': 'force', 'description': 'sum of all external forces and reactions, 3 components; '
                                                                      'zero in equilibrium (quasi_static)'},
                'th/<title>': {'description': 'OpenRadioss th_to_csv columns (verif/crash/run_rad.py); attribute '
                                              'title = the CSV header; group attribute columns = the CSV order'},
            }},
        'fields.h5': {
            'format': 'hdf5',
            'description': 'mesh/ once (a batch: one group per coupon, file attribute groups) (X0, conn padded with -1, nen, element_type -> attribute element_types, '
                           'block, part, material, element_id, node_id), frames/time and frames/increment (nf,), '
                           'node/<name> (nf, nn[, k]), element/<name> (nf, ne[, k]); float32 storage: attribute '
                           'float32_max_rel_error per dataset.',
            'quantities': {
                'node/U': {'dimension': 'length', 'description': 'displacement'},
                'node/V': {'dimension': 'velocity', 'description': 'half-step velocity'},
                'node/ROT': {'dimension': 'angle', 'description': 'rotation vector (sum of w dt)'},
                'element/active': {'dimension': 'none', 'description': '1 alive, 0 eroded'},
                'element/thickness': {'dimension': 'length'},
                'element/S': {'dimension': 'stress', 'description': 'mean stress over the points (3: shell 11 22 12 '
                                                                    'element frame; 6: 11 22 33 12 23 13)'},
                'element/Mises': {'dimension': 'stress', 'description': 'largest von Mises stress over the points'},
                'element/PEEQ': {'dimension': 'strain', 'description': 'largest equivalent plastic strain'},
                'element/EINT': {'dimension': 'energy', 'description': 'internal energy of the element'},
                'element/RF': {'dimension': 'ratio', 'description': 'smallest reserve factor so far (strength assessment; at most '
                                                                    '1000, nan: not checked)'},
                'element/RF_ply': {'dimension': 'none', 'description': 'its ply (0 at the bottom, -1: no plies)'},
                'element/RF_point': {'dimension': 'none', 'description': 'its point through the thickness (0 at the bottom)'},
                'element/RF_ip': {'dimension': 'none', 'description': 'its in-plane integration point'},
                'element/RF_mode': {'dimension': 'none', 'description': 'its criterion and mode: index in summary.json '
                                                                        'strength.labels'},
                'element/RF_time': {'dimension': _T, 'description': 'its time'},
            }},
        'schema.json': {'format': 'json', 'description': 'this schema'},
    },
}


def write_schema(path):
    r"""Write :data:`SCHEMA` as JSON

    Parameters
    ----------
    path : str
        File to write.
    """
    with open(path, 'w') as f:
        json.dump(SCHEMA, f, indent=1)
        f.write('\n')


_TYPES = {'str': str, 'int': int, 'float': (int, float), 'dict': dict, 'list': list, 'bool': bool, 'null': type(None)}


def _type_ok(v, spec):
    for t in spec.split('|'):
        if t == 'int' and isinstance(v, bool):
            continue
        if isinstance(v, _TYPES[t]):
            return True
    return False


def _reject(c):
    raise ValueError('non-finite constant %s' % c)


def _strict_loads(text):
    r"""``json.loads`` that rejects NaN, Infinity and -Infinity"""
    return json.loads(text, parse_constant=_reject)


def _check_json(path, spec, problems, required=True):
    name = os.path.basename(path)
    try:
        text = open(path).read()
    except OSError:
        if required:
            problems.append('%s: missing' % name)
        return None
    try:
        d = _strict_loads(text)
    except ValueError as e:
        problems.append('%s: invalid JSON (%s)' % (name, e))
        return None
    _check_keys(name, d, spec['keys'], problems)
    return d


def _check_keys(name, d, keys, problems):
    for k, ks in keys.items():
        if k not in d:
            if not ks.get('optional'):
                problems.append('%s: key %s missing' % (name, k))
            continue
        if not _type_ok(d[k], ks['type']):
            problems.append('%s: key %s has type %s, expected %s' % (name, k, type(d[k]).__name__, ks['type']))


def validate(run_dir):
    r"""Check a run folder against :data:`SCHEMA`; returns the list of problems (empty if valid)

    Checks: the JSON files that must exist for the state (manifest, status, schema, events;
    summary when the state is not running; error when failed or killed), their keys and types,
    no NaN/Infinity, every line of ``events.jsonl``; ``history.h5``: equal row counts, the
    ``units``/``dimension``/``description`` attributes, ``n_rows``; ``fields.h5``: mesh datasets,
    frame counts. HDF5 checks are skipped without h5py.

    Parameters
    ----------
    run_dir : str
        The run folder.

    Returns
    -------
    list of str
        The problems.
    """
    P = lambda f: os.path.join(run_dir, f)
    F = SCHEMA['files']
    problems = []
    _check_json(P('manifest.json'), F['manifest.json'], problems)
    st = _check_json(P('status.json'), F['status.json'], problems)
    if not os.path.exists(P('schema.json')):
        problems.append('schema.json: missing')
    state = st.get('state') if st else None
    done = state not in (None, 'starting', 'running')
    if done:
        sm = _check_json(P('summary.json'), F['summary.json'], problems)
        if sm is not None:
            for c in sm.get('checks', []):
                for k in ('name', 'value', 'comparison', 'threshold', 'passed', 'severity'):
                    if k not in c:
                        problems.append('summary.json: check without %s' % k)
    if state in ('failed', 'killed'):
        _check_json(P('error.json'), F['error.json'], problems)
    try:
        with open(P('events.jsonl')) as f:
            for i, line in enumerate(f):
                try:
                    e = _strict_loads(line)
                except ValueError as ex:
                    problems.append('events.jsonl line %d: invalid JSON (%s)' % (i + 1, ex))
                    continue
                _check_keys('events.jsonl line %d' % (i + 1), e, F['events.jsonl']['keys'], problems)
    except OSError:
        problems.append('events.jsonl: missing')
    try:
        from crashproof.results.writer import h5_file
        import h5py   # noqa: F401
    except ImportError:
        return problems
    if os.path.exists(P('history.h5')):
        with h5_file(P('history.h5'), 'r') as f:
            n = int(f.attrs.get('n_rows', -1))
            cols = json.loads(f.attrs.get('columns', '[]'))
            for c in cols:
                if c not in f:
                    problems.append('history.h5: column %s listed but missing' % c)
                    continue
                ds = f[c]
                if ds.shape[0] != n:
                    problems.append('history.h5: %s has %d rows, n_rows %d' % (c, ds.shape[0], n))
                for a in ('units', 'dimension', 'description'):
                    if a not in ds.attrs:
                        problems.append('history.h5: %s without attribute %s' % (c, a))
            if done and not int(f.attrs.get('complete', 0)):
                problems.append('history.h5: not marked complete at the end of the run')
    if os.path.exists(P('fields.h5')):
        with h5_file(P('fields.h5'), 'r') as f:
            for grp in json.loads(f.attrs.get('groups', '[""]')):
                g = (grp + '/') if grp else ''
                for k in ('X0', 'conn', 'nen', 'element_type', 'block', 'part', 'material'):
                    if g + 'mesh/' + k not in f:
                        problems.append('fields.h5: %smesh/%s missing' % (g, k))
                nf = f[g + 'frames/time'].shape[0] if g + 'frames/time' in f else -1
                for loc in ('node', 'element'):
                    for k in f.get(g + loc, {}):
                        ds = f[g + loc][k]
                        if ds.shape[0] != nf:
                            problems.append('fields.h5: %s%s/%s has %d frames, expected %d'
                                            % (g, loc, k, ds.shape[0], nf))
                        if 'units' not in ds.attrs:
                            problems.append('fields.h5: %s%s/%s without units' % (g, loc, k))
    return problems

