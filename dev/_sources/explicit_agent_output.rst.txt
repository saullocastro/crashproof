.. _explicit-agent-output:

Output for AI agents
====================

A run of crashproof is often started, watched and judged by a program, an AI
agent or a script, not by a person in front of ParaView. Such a reader needs
four things, each at the smallest cost in tokens and parsing:

(a) whether the run is alive and how far it is;
(b) what model was run, with which code and settings;
(c) the key results and quality checks, in a few hundred tokens;
(d) any history or field array, loaded directly, without parsing text.

Every run can therefore write a *run folder* (:mod:`crashproof.results`):
small structured things in JSON, arrays in HDF5, a schema that describes both,
a reader API and a command line summary. The VTK series
(:mod:`crashproof.explicit.vtk_out`) and the CSV histories stay as they were;
the run folder is written in addition.


Layout
------

.. list-table::
    :header-rows: 1
    :widths: 18 22 60

    * - File
      - Written
      - Contents
    * - ``manifest.json``
      - once, at the start
      - schema version; crashproof version, path, git commit and dirty flag;
        host, process, batch job id, library versions, command line; input
        files with sha256 and size; unit system; model summary (nodes,
        elements per element type, blocks, parts and materials with their
        deck identifiers, rigid bodies, contacts, walls, loads, monitors);
        solver settings (device and its name, precision, device-time mode,
        CUDA graphs, ``dt_factor``, initial and element increments, mass
        scaling kind and target, booking of the viscous hourglass work
        ``hg_visc_energy``, compiled blocks/contacts/rigid bodies)
    * - ``status.json``
      - every ``status_every`` s (10), atomically, and at the end
      - state (``starting``, ``running``, ``finished``, ``stopped``,
        ``failed``, ``killed``), time, end time, progress, increment, dt,
        wall time, ms per increment (mean and since the last status), ETA,
        energies, energy error, eroded elements, contact rebuilds, counts of
        events, the last five warnings, rows and frames written, pid, host,
        job id, ``updated_at``
    * - ``events.jsonl``
      - appended as they happen
      - one JSON object per line: ``run_start``, ``warning`` (Python
        warnings of the run), ``erosion``, ``sensor``, ``contact_rebuilds``,
        ``dt_drop``, ``short_increment`` (what sets the increment when it is
        below 1 % of the first one), ``energy_error``, ``contact_energy`` (a contact has given
        energy to the model, once for each contact: :doc:`contact`), ``nonfinite``, ``field_frame``,
        ``checkpoint``, ``stop``, ``error``, ``run_end``; after ``nonfinite`` (energies that are not finite) the run
        ends in the state ``failed``, with the row of that time as its last one; each with wall time,
        UTC time, level, message, model time, increment and data
    * - ``summary.json``
      - at the end (also after a failure)
      - state and stop reason; time reached; increments, wall time, ms per
        increment; dt (initial, min, max, final); mass (total, unscaled,
        added %); eroded elements; per energy group: final energies, energy
        balance error (final, largest), ALLHG/ALLIE and ALLKE/ALLIE (largest,
        final); metrics of the key histories (final, min, max, peak with its
        sign, time of the peak); quality checks; files with sizes
    * - ``error.json``
      - on failure only
      - exception type, module, message, traceback, context (time,
        increment, dt, wall time, last warnings)
    * - ``history.h5``
      - flushed every 30 s and at the end
      - one dataset per quantity, rows in time; gzip and shuffle, chunked;
        attributes ``units``, ``dimension``, ``description``, ``key``,
        ``title``; file attributes ``n_rows``, ``complete``, ``columns``
    * - ``fields.h5``
      - one frame at a time
      - ``mesh/`` once (``X0``, ``conn`` padded with -1, ``nen``,
        ``element_type``, ``block``, ``part``, ``material``, ``element_id``,
        ``node_id``), ``frames/time``, ``frames/increment``, ``node/<name>``
        (U, V, ROT; nf x nn x 3), ``element/<name>`` (active, thickness, S,
        Mises, PEEQ, EINT; nf x ne [x k]); float64 or float32
    * - ``schema.json``
      - at the start
      - ``SCHEMA`` in :mod:`crashproof.results.schema`: every file and key with its
        type, dimension and meaning

Rules that a reader can rely on:

- **Stable keys.** Key names change only with the major schema version
  (``schema_version``, now ``1.0``); new keys may be added.
- **No NaN in JSON.** A non-finite float is written as ``null`` and its key
  path is listed in the ``notes`` of the file (the JSON is strict, it parses
  in every language).
- **Units.** Every quantity has a *dimension* (``energy``, ``force``, ...) and
  the unit this dimension has in the unit system of the run,
  ``manifest.json["units"]``, derived from the mass, length and time units
  (OpenRadioss ``/BEGIN``: g, mm, ms give N, mJ, MPa; kg, mm, ms give kN, J,
  GPa; the coupon decks, tonne, mm, s, give N, mJ, MPa). A run without
  declared units writes ``"model"``.
- **Atomic files.** ``manifest.json``, ``status.json`` and ``summary.json``
  are written to a temporary file in the folder and renamed over the old one:
  a reader never sees a partial file. The HDF5 files are opened, appended to
  and closed at each flush, without HDF5 file locking (which fails on NFS and
  Lustre); the reader retries the rare open that meets a flush.
- **Dead runs.** A run killed with SIGKILL, out of memory or by a node failure
  cannot write its end. Its ``status.json`` stays ``running`` while its
  ``updated_at`` grows old; the reader reports the state ``stale`` when the
  status is older than three update intervals plus a minute. SIGTERM (the
  batch walltime) and Ctrl-C are caught: ``error.json`` and a summary with
  state ``killed`` are written before the process ends. Under Slurm,
  ``scancel`` and the walltime send SIGTERM to job steps and to the batch
  shell only, not to a program the batch script started directly; that
  program is killed with SIGKILL after ``KillWait`` (120 s on DelftBlue) and
  its folder stays ``running`` (``stale`` later). Start the run as a job
  step, ``srun python run.py``, (or ``exec python run.py``) so that it gets
  the SIGTERM (verif/crash/plydt/sigterm_gpu.slurm: without ``srun`` the
  folder stayed ``running``; with ``srun`` it was ``killed`` 0.7 s after the
  signal).
- **One folder per run.** A folder that holds a run is not overwritten unless
  asked (``overwrite=True``, ``--overwrite``), and then only the files of the
  layout are removed.


Quality checks
--------------

``summary.json["checks"]`` lists each check with its value, comparison,
threshold, result (``true``, ``false``, or ``null`` when informational or not
applicable) and severity; ``checks_passed`` is false when a check of severity
``error`` or ``warning`` failed. Defaults
(:data:`crashproof.results.metrics.DEFAULT_CHECKS`; ``thresholds=`` replaces
them):

.. list-table::
    :header-rows: 1
    :widths: 22 48 15 15

    * - Check
      - Value
      - Threshold
      - Severity
    * - ``completed``
      - the run reached its end time
      - true
      - error
    * - ``finite``
      - all history values finite (quantities declared ``allow_nan``, e.g.
        the ``th/`` columns not computed, excluded)
      - true
      - error
    * - ``energy_balance``
      - largest `|e|`, see below
      - 0.05
      - error
    * - ``hourglass_ratio``
      - largest ALLHG/ALLIE over the rows with ALLIE above 1 % of its maximum
      - 0.10
      - warning
    * - ``added_mass``
      - mass added by mass scaling, % of the unscaled mass
      - 5
      - warning
    * - ``dt_drop``
      - smallest stable increment / initial increment
      - 0.01 (at least)
      - warning
    * - ``kinetic_ratio``
      - final ALLKE/ALLIE (small in a quasi-static run)
      - none
      - info
    * - ``eroded_fraction``
      - eroded elements / elements
      - none
      - info
    * - ``reserve_factor``
      - smallest reserve factor; only with ``strength=``, see :doc:`design_checks`. Fails also when an element was
        eroded or had a stress that is not finite
      - ``required_rf``
      - error
    * - ``quasi_static``
      - verdict of the quasi-static assessment; only with ``quasi_static=``, see :doc:`design_checks`
      - true
      - warning

Energy balance error, as defined by the OpenRadioss Reference Guide for
``/STOP`` (and :class:`~crashproof.explicit.sensors.StopCriteria`):

.. math::
    e = \frac{E_k + E_i + E_c + E_v}{E_{k,0} + E_{i,0} + E_{c,0} + E_{v,0} + W - W_0} - 1

with `E_k` ALLKE, `E_i` ALLIE (incl. hourglass), `E_c` ALLCT, `E_v` ALLVD (the
viscous dissipation the coupon solver reports apart, as Abaqus in ETOTAL), `W`
ALLWK and index 0 the first history row. Rows whose denominator is below
``1e-3`` of its largest magnitude are skipped (a run that starts from rest has
`0/0` there). The summary computes every metric from the histories of
``history.h5`` (:mod:`crashproof.results.metrics`), so a reader recomputes
them from the file with the same functions.


Writing a run folder
--------------------

General solver (:class:`~crashproof.explicit.agent_output.AgentOutput`, a
monitor; history rows at the first increment at or after each multiple of
``hist_dt``, as ``/TFILE``)::

    from crashproof.explicit.from_radioss import model_from_radioss, solver_from_radioss
    from crashproof.explicit.agent_output import AgentOutput, node_probe

    model = model_from_radioss('tube_crash_0000.rad')
    s = solver_from_radioss(model)
    out = AgentOutput(s, 'runs/tube', hist_dt=0.01, fields_dt=0.5,
                      probes=[node_probe('impactor_U3', nodes=[17], what='U', comp=2)])
    summary = out.run()          # s.run() with the output; error.json on an exception

With :class:`~crashproof.explicit.sensors.Controls`: ``out.run(controls=c)``.
Used as a context manager (``with AgentOutput(...) as out: ...``) it writes
the failure files when the block raises.

OpenRadioss decks (``verif/crash/run_rad.py``): ``--run-dir DIR`` writes the
run folder besides the CSV in the ``th_to_csv`` layout; every CSV column is a
dataset ``th/<column>`` (attribute ``title``: the CSV header, dimension from
the group type and variable), with the same values in full precision.
``--fields-dt`` adds frames, ``--float32-fields`` stores them in float32::

    ~/bin/pyfex verif/crash/run_rad.py tube_crash_0000.rad --run-dir runs/tube --fields-dt 0.5

Coupons (``verif/run_coupon.py``, :mod:`crashproof.coupon_output`):
``--run-dir DIR`` writes one folder for the run (one coupon or a batch): the
``_fd.csv`` columns (``u``, ``F``, energies) and the deleted elements per
coupon (a batch prefixes them with ``<coupon>/`` and gives one energy group per
coupon), the frames of the ``_fields.npz`` in float64 (one ``fields.h5`` group
per coupon of a batch) and the node displacements. The status is written from
the last history row, so the fused solver is not synchronised for it.

Any other driver can use :class:`~crashproof.results.writer.RunWriter`
directly (``write_manifest``, ``status``, ``event``, ``history.append``,
``open_fields``, ``finish``, ``fail``).


Reading a run folder
--------------------

Command line (at most about 40 lines; ``--json`` gives the same content as
one JSON object, ``--validate`` checks the folder against the schema,
``--find`` summarises every run folder below a directory,
``--all-metrics`` adds the metrics of every history)::

    $ python -m crashproof.results runs/alm
    run runs/alm  state FINISHED (end time reached)
    code crashproof 0.1.0.dev0 git 5692000a03 (dirty) | host hpc12 pid 46176
    input AL_MEMBRANE_0000.rad (sha256 d64be67faf96), AL_MEMBRANE_0001.rad (sha256 0239c0fea616) | units kg mm ms (force kN, energy J, stress GPa)
    model AL_MEMBRANE: nodes 8, elements 1 (hex8 1) | parts 1, materials 1
    solver CrashSolver cpu fp64 | dt0 0.0001449 (factor 0.9) | mass scaling none
    progress t 0.1 / 0.1 (100.0 %) | inc 693 | dt 7.714e-05 | wall 3.7 s | 5.33 ms/inc | eta 0 s
    energies [J] ALLKE 0.0003351 ALLIE 0.6083 ALLWK 0.6087 ALLHG 0 ALLCT 0
    quality energy error final 1.47e-05 %, max 0.00198 % | HG/IE max 0 % | KE/IE final 0.0551 % | added mass 0 % | eroded 0 / 1
    key results (peak @ t_peak | final):
      ALLKE                  [J] 0.0003568 @ 0.0336 | 0.0003351
      ALLIE                  [J] 0.6083 @ 0.09964 | 0.6083
      ...
    checks PASSED: completed PASS; finite PASS; energy_balance 1.98e-05 <= 0.05 PASS; hourglass_ratio 0 <= 0.1 PASS
           added_mass 0 <= 5 PASS; dt_drop 0.992 >= 0.01 PASS; kinetic_ratio 0.000551 (info); eroded_fraction 0 (info)
    events 0 warnings, 0 errors, 4 total
    files events.jsonl 702 B, fields.h5 61.3 kB, history.h5 578.7 kB, manifest.json 3.6 kB, ...

Python (:func:`crashproof.results.open_run`; the JSON parts need no h5py)::

    from crashproof.results import open_run
    r = open_run('runs/tube')
    r.state                                   # 'running', 'finished', 'failed', 'stale', ...
    r.status['progress'], r.status['eta_s']
    r.summary['checks_passed'], r.summary['energy_balance']
    r.events(level='warning', last=5)
    r.quantities()                            # {name: {units, dimension, description, key, shape}}
    t, ie = r.history('time'), r.history('ALLIE')
    H = r.histories('time', 'th/RWALL_1_FNX')  # several at once
    r.metrics('ALLKE')                        # peak, time of peak, final, ...
    r.frames()                                # frame times and increments
    U = r.field('node/U', frame=-1)           # (nn, 3) at the last frame
    peeq = r.field('element/PEEQ', frame=None)  # (nf, ne), all frames
    mesh = r.mesh()                           # X0, conn, part, material, ...

Plain ``json`` and ``h5py`` (no crashproof needed)::

    import json, h5py
    st = json.load(open('runs/tube/status.json'))
    sm = json.load(open('runs/tube/summary.json'))
    with h5py.File('runs/tube/history.h5', 'r', locking=False) as f:
        cols = json.loads(f.attrs['columns'])
        t = f['time'][:]
        ie = f['ALLIE'][:]; unit = f['ALLIE'].attrs['units']
    with h5py.File('runs/tube/fields.h5', 'r', locking=False) as f:
        U_last = f['node/U'][-1]              # one frame read, not the whole dataset
        conn = f['mesh/conn'][:]

A worked example that runs a small model, reads its folder through the three
routes above and shows the failure files of a run that raises is
``verif/crash/output/agent_output_example.py``.


Cost
----

The output does per increment only what is due: a comparison of the increment
or the time with the next output mark and one clock read for the status. A
history row reads the energies and the probes and appends them to lists in
memory; the HDF5 file is written every 30 s. On the GPU, in the device-time
mode of the solver, the time is read (a host synchronisation) only every
``device_check_every`` increments (16), and the energies only for a history
row, so the output adds no synchronisation per increment beyond what the
history output needs (``tests/test_results.py::test_device_time_reads``).
Measured on the CPU (``verif/crash/output/agent_output_overhead.py``, 4
threads), the time spent in the output per increment is 0.18 % of the
increment with history rows at the ``/TFILE`` interval and 0.55 % with a row
every increment on the QA deck CRA2AV4 (768 shells, TYPE7 contact, 25 ms per
increment); see :ref:`explicit-verification-output`.


Limits
------

- The HDF5 files are not written in SWMR mode (it needs a POSIX file system,
  which network file systems are not): a reader opening them during a flush
  retries; ``history.h5`` holds the rows up to the last flush (``n_rows``),
  ``status.json`` gives the rows recorded so far.
- Beams, trusses and springs are lines in the frames and in the VTK files. Beams and trusses fill
  ``SF`` (axial force, shear forces), ``SM`` (torque, bending moments) in the local axes, ``LE``
  (logarithmic axial strain), ``PEEQ`` and ``Mises`` (largest of the section points; no ``Mises`` for the resultant beam), ``FAILED`` (failed fraction
  of the section); other elements have zeros there. ``history.h5`` has the same as probes, named
  ``beam<block>_force``, ``truss<block>_peeq`` and so on
- The general solver's frames have the element data of the VTK output
  (stresses averaged over the integration points); per-point data are not
  written.
- Contact rebuilds are counted per status interval, not reported one by one.
