Batching
========

Several models can be solved together as one system of disjoint meshes. On a
GPU this gives each kernel launch more independent work. The general solver
and the coupon solver have their own implementations. To run many designs
of a parametric model, start with :doc:`design_studies`, which uses the batches of the general solver
as one of its ways to run.


Batches of general models
-------------------------

:class:`~crashproof.explicit.batch_models.BatchSolver` takes several
:class:`~crashproof.explicit.model.CrashModel`, the *designs*, and advances them with one
time increment, or each with its own (:ref:`batch-device-time`):

.. code-block:: python

    from crashproof.explicit.batch_models import BatchSolver

    s = BatchSolver([build(t=t) for t in (1.0, 1.5, 2.0)], device='cuda')
    for k in range(3):
        s.output(k, 'runs/%d' % k, hist_dt=1e-5)      # a run folder per design
    summaries = s.run_outputs()

The designs share no node, so their equations of motion are uncoupled. What they
share is the increment, the smallest one over the designs that still advance,

.. math::
    :label: batch-dt

    \Delta t = f \min_k \Delta t_k

with the smallest element, contact and nodal time step :math:`\Delta t_k` of design
:math:`k` and the safety factor :math:`f`. A design with small elements therefore slows down
all others; ``n_governed`` of each design counts the increments that it has set, and ``dt_stop``
ends a design whose own increment collapses.

**What is evaluated together.** The nodal operations, and the shell and solid blocks at the
same position of the models that have the same class, options and
material values. Thicknesses and meshes may differ. With ``device_time=True`` also the compiled TYPE7, TYPE24 and TYPE25
contacts at the same position with the same type and settings (:mod:`crashproof.explicit.batch_contact`); the gaps of a TYPE7 may differ. All other blocks (beams, springs, cohesive elements, ...), the
contacts, walls, rigid bodies, ties and follower loads are evaluated per
design, in its own node numbers. There is no contact between designs, so they may lie at the same place: also in a joined
contact each design searches its own candidates among its own segments.

**Agreement.** At the same increments a design moves as in its own run. This was checked for all cases of
``verif/crash/distributed`` (46 combinations of elements, contacts, ties, rigid bodies, walls,
sensors, damping and pressure, torch and compiled) with
``verif/crash/batch/check_batch.py``: with compiled blocks every nodal, element and contact array is
equal bit for bit, and the energies and the sensors that sum over a model agree to 2e-15; with torch blocks the arrays
agree to 2e-11 or better. With its own, larger increments a design run alone differs by the error of the time
integration, and where folds touch these differences may grow, as between
any two runs with different increments.

**Results per design.** ``s.views[k]`` reads like the solver of design :math:`k`
alone: fields, energies, blocks, contacts. Probes, monitors, stop criteria and
run folders work on it.

**End of a design.** A design that is stopped by its monitor, or that fails, keeps its last state and no
longer takes part; the others continue. A failure is an energy that is not
finite, or an error raised by a contact, wall, rigid body, load or monitor of the
design. An error raised inside a joined element block ends the batch.

**Refused.** Different end times or safety factors (in the default mode), selective mass scaling, bolt
pretension, initial states of a deck, section forces, state hand-over, and models
that share objects. The error names the reason. A batch has no restart files.

.. _batch-device-time:

Own time increments
~~~~~~~~~~~~~~~~~~~

With ``BatchSolver(models, device_time=True)`` the time and the time increment are kept on the device
(:ref:`compiled-device-time`), with one value per design. Design :math:`k` then advances with

.. math::
    :label: batch-dt-own

    \Delta t_k = \min(f_k \, \Delta t_k^{\mathrm{stable}},\; T_k - t_k)

to its own end time :math:`T_k` with its own safety factor :math:`f_k`, and does not slow down the others. Amplitudes
are evaluated at the time of each design. The designs take the increments of their own runs, so the result of a design does not
depend on the batch it is in: in ``test_batch_device`` all arrays equal those of the own runs in the device-time mode bit for bit, for designs of
different size that end at different increments. The energies agree to 1e-12, because the work is added in another order.

The host reads one small table of all designs at most every 64 increments, and at each increment that may be the last
one of a design. A design that fails between two looks keeps the number and the time of its last finite
increment. Monitors, probes and histories of a design read its state when they are due; a monitor that looks at every
increment costs a synchronisation per increment.

The mode needs what the device-time mode of a single model needs: compiled blocks, contacts and rigid bodies, and
no hooks on the host. Damping, all rigid walls, sensors and stop criteria run in it, each design with its own. When a sensor of one design needs a
look of the host, one read covers all designs that are due. Contacts switched by a sensor are not joined with those of other designs. Pretension is
refused in a batch, as in the default mode. The error names the design and the part that does not fit. With conventional mass scaling
the designs need the same target increment.

**CUDA graphs.** With ``cuda_graph=True`` in addition, the increment of all designs is replayed from three CUDA graphs
(:doc:`compiled_blocks`). The graphs are captured again when a design ends, and the graph of the contact forces also when
a contact needs larger buffers. Contact searches stay on the host. Without ``device_time=True`` the option is refused: the
value of the time increment on the host would be fixed in the graphs. On the CPU, ``test_batch_device`` records the operations of an increment and
repeats them until all designs have ended: the results equal the own runs bit for bit, and no operation reads a tensor on the host.

**Launches per increment.** Counted on the CPU for clamped plates of 100 shells and tubes of 72 shells with self-contact
(``verif/crash/batch/count_launches.py``; an increment without contact search; every tensor operation counts as
one launch):

.. list-table::
    :header-rows: 1

    * - Design
      - Mode
      - Launches, 1 design
      - 4 designs
      - 16 designs
      - Host reads, 1 / 4 / 16 designs
    * - Plate
      - default
      - 107
      - 145
      - 145
      - 14 / 11 / 11
    * - Plate
      - ``device_time``
      - 129
      - 115
      - 126
      - 0 / 0 / 0
    * - Tube
      - default
      - 164
      - 340
      - 892
      - 17 / 23 / 59
    * - Tube
      - ``device_time``
      - 197
      - 186
      - 199
      - 1 / 1 / 1

The one read of the tubes is the test whether a node has moved so far that a design needs a new contact search. The searches run
per design on the host's schedule: every 20 increments, or earlier after large displacements. In 40 increments each
tube searched twice; an increment in which 8 of 16 tubes search has 790 launches and 51 reads.

The times of the device-time mode and of the graphs on a GPU are not measured yet. ``verif/crash/batch/gpu_fastbatch.slurm`` runs the CUDA tests
and measures both against the default mode. The tables below are for the default mode.

Measured times
~~~~~~~~~~~~~~

**Cost on a CPU.** On the same number of cores, separate processes are faster than a batch. Eight
designs on eight cores of a Xeon Gold 6130, as eight processes with one thread or as one batch with eight
threads; time per increment divided by the number of designs
(``verif/crash/batch/time_batch.py``, double precision):

.. list-table::
    :header-rows: 1
    :widths: 40 15 15 15 15

    * - Design
      - Blocks
      - Processes [ms]
      - Batch [ms]
      - Batch / processes
    * - Plate, 100 shells
      - compiled
      - 0.18
      - 0.28
      - 1.5
    * - Plate, 900 shells
      - compiled
      - 0.62
      - 1.26
      - 2.0
    * - Plate, 10,000 shells
      - compiled
      - 4.62
      - 6.02
      - 1.3
    * - Tube with self-contact, 288 shells
      - compiled
      - 0.43
      - 0.75
      - 1.7
    * - Tube with self-contact, 1,152 shells
      - compiled
      - 0.94
      - 1.65
      - 1.7
    * - Plate, 100 shells
      - torch
      - 1.34
      - 2.63
      - 2.0
    * - Plate, 900 shells
      - torch
      - 3.22
      - 10.4
      - 3.2
    * - Plate, 10,000 shells
      - torch
      - 29.2
      - 42.5
      - 1.5

A batch does gain on a single core, when the models are small, because it runs the Python code of the increment
once for all designs. Eight plates of 100 shells take 0.65 ms per increment and design in
a batch and 1.42 ms alone (torch blocks: 3.0 and 11.8 ms); eight tubes of 288 shells with self-contact 2.1 and 3.0 ms;
eight plates of 900 shells 4.4 and 5.1 ms. On a CPU, use processes, and a batch only when there are more
designs than cores and the models have a few hundred elements.

**On a GPU a batch pays off.** One slice of an A100 (MIG 1g.10gb), compiled blocks and contacts, ms per increment and design (job
2329513, ``verif/crash/batch/batch_gpu_2329513.txt``; 300 increments, one series, not repeated):

.. list-table::
    :header-rows: 1

    * - Design
      - Alone
      - 4 designs
      - 8 designs
      - 16 designs
      - Gain
    * - Plate, 100 shells
      - 1.08
      - 0.32
      - 0.17
      - 0.085
      - 13
    * - Plate, 900 shells
      - 1.08
      - 0.34
      - 0.19
      - 0.12
      - 9.3
    * - Plate, 10,000 shells
      - 1.42
      - 0.85
      - 0.76
      - 0.75
      - 1.9
    * - Tube with self-contact, 288 shells
      - 1.85
      - 0.92
      - 0.70
      - 0.59
      - 3.1
    * - Tube with self-contact, 1,152 shells
      - 1.88
      - 0.97
      - 0.75
      - --
      - 2.5 (8 designs)

Small models gain most, because the launches of the kernels cost more than their work. With contact the gain is smaller: the contact
kernels are launched per design. The 288-shell tubes are still faster in 8 processes on 8 CPU cores (0.43 ms, table above) than
in a batch on this slice. The run of 16 tubes of 1,152 shells gave no result within its limit of 300 s. "Alone" is the solver with the time increment on the
host, the mode of the batch; a design alone can also run with the time increment on the device and CUDA graphs, where its model allows it
(:doc:`gpu_notes`).

In five cases of ``check_batch.py`` (shells, solids, TYPE25 contact, ties, hooks) all nodal, element and contact arrays on the GPU equal
those of the own runs bit for bit; the energies agree to 6e-16.


Batches of coupons
------------------

Several coupons can be solved together as one model made of disjoint
meshes, :func:`.concat_models`. No data structure of the coupon solver knows about
the batch: the elements of different coupons share no node, so their
equations are uncoupled, and the concatenated model advances each coupon
exactly as it would alone, with the increment of the batch.

The concatenation

* appends the nodes and offsets the connectivity of each model by the
  number of nodes before it;
* maps the materials of each model to those of the first one by name, so
  that all coupons share one set of material objects (and one entry per
  material in the constant memory of the fused increment); models with a
  material that the first one lacks cannot be batched;
* keeps the orientations, the prescribed degrees of freedom and their values,
  and the element mass-scaling factors of each model (``ms_factor_override``),
  so that every coupon keeps its own mass;
* renames the node groups ``<k>:<name>``, with the position `k` of the
  model in the batch, so that the history gives the reactions of each
  coupon; ``offsets`` holds the first element of each model;
* requires the same step time and amplitude time for all models, and takes
  the bulk viscosity, the increment factor and the deletion rule of the
  first one.

The increment of the batch is the smallest stable increment over all its
elements, :eq:`ei-dt`, so a coupon with a finer mesh sets the increment of
the others. The energies of :meth:`crashproof.solver.Solver.history` are those
of the whole batch; the reactions and displacements are per coupon.

The gain was measured on the fused CUDA solver with copies of an open-hole
coupon of 45,780 elements, before damage: see :doc:`performance`. With the
eager torch solver batching gave no gain: 141.6 ms per increment for 8
coupons against 17.1 ms for one.
