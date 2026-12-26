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
:class:`~crashproof.explicit.model.CrashModel`, the *designs*, and advances each with its own time increment
(:ref:`batch-device-time`; the default on CUDA when all designs support it) or all with one:

.. code-block:: python

    from crashproof.explicit.batch_models import BatchSolver

    s = BatchSolver([build(t=t) for t in (1.0, 1.5, 2.0)], device='cuda')
    for k in range(3):
        s.output(k, 'runs/%d' % k, hist_dt=1e-5)      # a run folder per design
    summaries = s.run_outputs()

The designs share no node, so their equations of motion are uncoupled. With the time
increment on the host (``device_time=False``, the default on the CPU) they share the increment, the smallest one over the designs that still advance,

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

With ``BatchSolver(models, device_time=True)``, the default on CUDA when all designs support it, the time and the time increment are kept on the device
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

**On a GPU a batch pays off.** One slice of an A100 (MIG 1g.10gb), compiled blocks and contacts, ms per increment and design (jobs 2385107 and 2386064,
``verif/crash/batch/batch_gpu_2385107.txt``; the faster of two series of 300 increments, which differ by at most 9 %). *Host*: one time increment
for all designs, on the host (``device_time=False``). *Device*: ``device_time=True``, the default on CUDA when all designs support it. *Graphs*:
``cuda_graph=True`` in addition:

.. list-table::
    :header-rows: 1

    * - Design
      - Mode
      - Alone
      - 4 designs
      - 8 designs
      - 16 designs
    * - Plate, 100 shells
      - host
      - 1.07
      - 0.33
      - 0.16
      - 0.084
    * - Plate, 100 shells
      - device
      - 0.89
      - 0.20
      - 0.10
      - 0.056
    * - Plate, 100 shells
      - graphs
      - 0.27
      - 0.069
      - 0.037
      - 0.022
    * - Plate, 900 shells
      - host
      - 1.09
      - 0.34
      - 0.19
      - 0.11
    * - Plate, 900 shells
      - device
      - 0.86
      - 0.21
      - 0.10
      - 0.066
    * - Plate, 900 shells
      - graphs
      - 0.31
      - 0.11
      - 0.078
      - 0.060
    * - Plate, 10,000 shells
      - host
      - 1.43
      - 0.85
      - 0.76
      - 0.75
    * - Plate, 10,000 shells
      - device
      - 0.88
      - 0.60
      - 0.58
      - 0.60
    * - Plate, 10,000 shells
      - graphs
      - 0.76
      - 0.59
      - 0.57
      - 0.59
    * - Tube with self-contact, 288 shells
      - host
      - 1.85
      - 0.92
      - 0.70
      - 0.59
    * - Tube with self-contact, 288 shells
      - device
      - 1.64
      - 0.45
      - 0.26
      - 0.16
    * - Tube with self-contact, 288 shells
      - graphs
      - 0.53
      - 0.19
      - 0.13
      - 0.11
    * - Tube with self-contact, 1,152 shells
      - host
      - 1.88
      - 0.97
      - 0.75
      - 0.64
    * - Tube with self-contact, 1,152 shells
      - device
      - 1.67
      - 0.47
      - 0.28
      - 0.19
    * - Tube with self-contact, 1,152 shells
      - graphs
      - 0.62
      - 0.27
      - 0.20
      - 0.18

- **Use the graphs when the designs support them.** They are the fastest mode in every case, 1.3 to 5.6 times faster than the time increment on the host.
- **Small models gain most from a batch**, because the launches of the kernels cost more than their work. With graphs, 16 plates of 100 shells take
  12 times less time per design than one alone, plates of 900 shells 5 times, tubes with self-contact 3.5 to 5 times.
- **Large models gain little.** Plates of 10,000 shells take 0.76 ms alone and 0.59 ms in a batch, and 4 designs are as good as 16: the slice is
  then busy with the elements. A whole A100 was not measured.
- **Shared contacts matter.** 16 tubes of 288 shells whose blocks and contacts are launched per design (``join=False``) take 0.56 ms (device) and
  0.30 ms (graphs) instead of 0.16 and 0.11 ms.
- With graphs, 8 or 16 tubes on this slice are faster per design than 8 processes on 8 CPU cores (0.13 and 0.11 against 0.43 ms for 288 shells;
  0.20 and 0.18 against 0.94 ms for 1,152 shells; table above).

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
