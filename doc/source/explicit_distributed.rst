Several GPUs: domain decomposition
==================================

:mod:`crashproof.explicit.distributed` runs one model of the general solver
in several processes, one device each, through ``torch.distributed``
(``gloo`` on the CPU, ``nccl`` on CUDA). It covers what a crash deck
usually has: solid and shell blocks, supports, loads, follower pressure, mass
scaling (conventional and selective), damping, rigid bodies
and walls, ties, RBE2/RBE3, springs, beams, fasteners, bolt pretension, cohesive
elements, the penalty contacts, the nodal time step, sensors, stop criteria and
restart files. The parts listed under `Not covered`_ are refused.


When to use it
--------------

**Use one GPU per run, and decompose only a model that does not fit in the memory of one GPU.**
A second GPU does not make a run faster (`Time per increment`_): with contacts and ties two
A100s were slower than one in every case measured, also at 542,400 elements; without contacts
and ties they were 1.3 times faster at 542,400 elements and slower at 84,400. For several runs,
start one run on each GPU.


Use
---

.. code-block:: python

    from crashproof.explicit.distributed import DistributedOutput, DistributedSolver, spawn

    def job(rank):                          # module-level function
        s = DistributedSolver(build_model(), device='cuda:%d' % rank, fuse=True)
        DistributedOutput(s, 'runs/tube', hist_dt=1e-5, fields_dt=1e-4).run()

    if __name__ == '__main__':
        spawn(job, 2, backend='nccl')       # 2 processes on this node

Every process builds the whole model and keeps its partition. ``fuse=True``
switches the blocks to their compiled versions, ``fuse='all'`` also the
Type25 contacts, rigid bodies and ties. Under ``torchrun`` or Slurm
call ``torch.distributed.init_process_group`` instead of ``spawn``. Creating
the solver, stepping it, and
:meth:`~crashproof.explicit.distributed.DistributedSolver.energies`,
:meth:`~crashproof.explicit.distributed.DistributedSolver.gather_nodal` and
:meth:`~crashproof.explicit.distributed.DistributedSolver.gather_elements` are
collective: all processes call them.


For a restart, every process writes and reads its own file, after the same
increment:

.. code-block:: python

    from crashproof.explicit.restart import load_restart, rank_path, save_restart

    save_restart(s, rank_path('tube.rst'))  # tube_r0of2.rst, tube_r1of2.rst
    s = DistributedSolver(build_model(), device='cuda:%d' % rank, fuse=True)
    load_restart(s, rank_path('tube.rst'))

The new run needs the same number of processes and the same partition; a file
of another partition is refused.


Design
------

**Partition.** The elements are divided by recursive coordinate bisection of
their centroids, along the longest side of each part, with an optional cost
per block. It needs no other package. The partition is fixed during the run.

**Interface nodes.** A node whose elements lie in several partitions is held
by each of them once *per element corner* (a copy). The element kernels,
which are unchanged, then leave the force of one element corner in ``fint``
at each copy. The partitions that share the node exchange these single terms
and add all of them in the order of one process: blocks, then elements, then
corners. Adding one partial sum per partition would send less but change the
last bits, because floating-point addition is not associative. All copies get
the same force, and with the same mass, supports and loads the same motion, so
the kinematics are not exchanged. The nodal masses and inertias are summed
once, at the start, in the same way.

**Time step.** The smallest element time step of all partitions
(``all_reduce`` with the minimum).

**Increment.** Velocities and displacements of the local nodes; element forces
of the local elements; exchange and sum at the interface; accelerations. In the
device-time mode the exchanges are queued on the GPU and the host does not wait
for them.

**Parts that join partitions.** Rigid bodies, rigid walls, ties (also with
rupture), RBE2/RBE3, springs, trusses, beams, joints, fasteners, cohesive elements and
interfaces and penalty ties connect nodes of any partitions. Their nodes are *shared*
(:class:`~crashproof.explicit.distributed.SharedNodes`): every process gets the
element forces at them, runs the unchanged operations of one process, and so has the
same bodies, ties and springs in the same state (``solver.shared.model``). The exchange
is six numbers per shared node and increment (three without rotations). This work
is repeated in every process and not divided: it does not get faster with more
GPUs. Restrict the secondary nodes of a wall to those that can reach it.

**Contacts.** An interface is divided by its secondary entities (nodes or edges,
:mod:`crashproof.explicit.distributed_contact`), for Type7, Type11, Type24 and Type25:

* *Ownership.* A secondary entity belongs to the process that counts its (first)
  node. This process finds its main segments, computes its pairs and keeps its friction and side.
  The main surface is not divided: each process searches the whole of it, so
  there are no search buckets to own and no pair is found twice or missed at a boundary.
* *Halo.* At a search every process receives the motion of all contact nodes,
  so the search distance and the candidates are those of one process. Until the next search it
  receives only its *ghosts*: the nodes of its candidate pairs that it does not hold. All
  processes search in the same increment.
* *Sum of the forces.* One process adds the pair forces at a node in the order pass,
  secondary entity, pair, node of the pair. The processes send the single terms, not
  partial sums, with the number of the secondary entity. The receiver sorts by it
  and adds in the order of one process.

A contact coupled to a cohesive interface (:class:`~crashproof.explicit.cohesive_contact.CohesiveContact`)
is divided if it is a compiled ``Type7``: every process has the whole interface, so it knows which nodes are bonded. Any other
coupled contact is evaluated whole in every process, and the device-time mode refuses it.

**Damping.** Rayleigh damping and dynamic relaxation act node by node: every
process damps its own nodes, and all processes damp the shared ones alike. Kinetic
relaxation compares the kinetic energy of all its nodes with that of the previous
increment, so all of them are shared.

**Selective mass scaling.** The conjugate gradient needs scalar products over all
scaled nodes in every iteration. All these nodes are shared and every process solves
the whole system. The result is that of one process bit for bit, but only
the element forces are divided: do not expect a shorter run.

**Follower pressure and pretension.** The loaded nodes and the nodes of the
pretension sections are shared, and every process evaluates the whole object. A
pressure that stops with its elements (``idel``) gets their deletion flags from all processes.

**Tet4 with nodal pressure.** The compiled kernel runs in two halves. Between them the
processes exchange the nodal volumes and pressure terms at the interface nodes, as single
terms like the forces: a second exchange per increment.

**Sensors and stop criteria.** They stay in ``model.monitors``. Every process evaluates them
after every increment on a view of the whole model
(:class:`~crashproof.explicit.distributed_hooks.GlobalState`) that gathers only what they read, so
they switch in the same increment in all processes. An energy sensor
adds the energies of elements and nodes in the order of one process; this gathers one number per
element or node in every increment. A distance or velocity sensor gathers its nodes only. The energy
error of :class:`~crashproof.explicit.sensors.StopCriteria` adds one sum per process, which is that of
one process to round-off: a run that stops exactly at the limit could stop one increment apart.

**Nodal time step.** The nodal stiffnesses of elements and contacts are
summed like the forces, and those of tied nodes, RBE2 and RBE3 are moved as in one process; the smallest step of all processes is used.

**Device-time mode.** The time step and the loop stay on the device (``device_time=True``) for the models that
one process can run in this mode, if every contact is a compiled Type7, Type24 or Type25 (``fuse='all'``), with their loads, driven motions,
rigid walls, damping, pretension and conventional mass scaling. Springs, beams, trusses and joints must have a compiled version. Sensors and stop criteria are evaluated by the host after every increment, so a
load, motion or contact switched by a sensor is refused in this mode. The host does not wait
for the device within an increment: the smallest time step, the search tests and the deletion flags of the contact
surfaces are reduced on the device. The lists of ghosts and of exchanged contact rows are filled up to a fixed
length, so messages keep their size between two searches. The host waits only for a search, at the check points
and for output. The results are those of the time step on the host, bit for bit.

**CUDA graphs.** With ``nccl``, ``cuda_graph=True`` records the increment, exchanges included, and replays it. After a
search that needs longer lists in one process, all processes record the contact part again. With ``gloo`` the
messages pass through the host, which a graph cannot record: the solver raises ``ValueError``.

**Energies and output.** Each process sums its own elements and the nodes it
counts (each interface node is counted once). Process 0 adds the parts when a
history row is due, gathers the fields when a frame is due, and writes the
JSON and HDF5 files of :doc:`explicit_agent_output` in the numbering of the
whole model.


Equality with one process
-------------------------

Motion, reactions, stresses, state variables, element energies, deletion and
time increments are equal bit for bit if an element gets the same result at any
position in its block. The model energies are added in another order and
agree to round-off; they do not act on the motion. See
:ref:`explicit-distributed-verification`.

Three cases are equal to round-off only:

* interface nodes at the doubled corner of a triangle written as a quadrilateral;
* torch blocks, whose matrix products over the whole block round by the position
  of the element;
* a spring, beam, cohesive or penalty-tie block that comes before a solid or shell block
  with common nodes in ``model.blocks`` (its forces are added last): put such blocks at the end.

Type7 and Type24 contacts differed by up to 5e-13 in the accelerations on two full A100s with ``nccl``. A matrix
product in the projection onto the main segment rounded by the number of pairs in the batch
(``verif/crash/distributed/probe_batch.py``). On CUDA its terms are now added one by one. This is bit for bit on two
MIG slices; the run on two full A100s has not been repeated yet.

The initial element constants come from such torch expressions for compiled blocks too.
They are therefore evaluated on the whole block and cut (``exact_setup=True``), which
needs the memory of one whole block at a time during the set-up. ``exact_setup=False``
avoids this and gives equality to round-off.


Time per increment
------------------

**Without contacts and ties.** Mixed model of ``verif/crash/distributed/time_distributed.py``
(``--model bodies``; compiled blocks; ties and contact of the benchmark of
:doc:`performance` removed, so the times are not those of its tables), A100 80 GB PCIe,
both GPUs in one node, ``nccl``:

.. list-table::
    :header-rows: 1
    :widths: 24 28 16 16 16

    * - Elements
      - Mode
      - 1 GPU [ms]
      - 2 GPUs [ms]
      - Exchange [ms]
    * - 84,400
      - time increment on the host
      - 1.84-1.86
      - 2.01-2.03
      - 0.27
    * - 84,400
      - device-time
      - 1.40-1.43
      - 1.68-1.69
      - 0.27
    * - 84,400
      - device-time, CUDA graphs
      - 1.23
      - not timed
      -
    * - 542,400
      - device-time
      - 4.67
      - 3.57
      - 0.56

Two GPUs are slower than one at 84,400 elements: without the exchange an increment
takes about as long with half the elements (1.41 ms in device-time mode). Costs that do
not depend on the number of elements probably dominate; this was not profiled. At
542,400 elements two GPUs are 1.3 times faster. A model that does not fit on one GPU
was not tried; it needs ``exact_setup=False`` if one block alone does not fit.

**With contacts and ties.** The mixed model with its Type25 contact and ties
(``--model mixed``, ``fuse='all'``), time increment on the host, ms per increment. The GPU
rows are two MIG slices of A100s, each with a process of its own on one CPU core; the slices
cannot use ``nccl``, so the exchange passes through the host (``gloo``). They are not times of two full
GPUs. CPU: one thread per process.

.. list-table::
    :header-rows: 1
    :widths: 16 32 17 17 18

    * - Elements
      - Device
      - 1 process
      - 2 processes
      - 4 processes
    * - 14,700
      - CPU
      - 42-48
      - 38-40
      - 30
    * - 84,400
      - CPU
      - 250
      - 186
      - 130
    * - 84,400
      - MIG slices, ``gloo``
      - 6.69
      - 9.15
      -
    * - 542,400
      - MIG slices, ``gloo``
      - 36.3
      - 30.9
      -

On two full A100 80 GB PCIe GPUs of one node (linked through the system, no NVLink),
``nccl``, same model and fusion, ms per increment:

.. list-table::
    :header-rows: 1
    :widths: 22 18 15 15 15 15

    * - Model
      - Elements
      - 1 GPU, host
      - 1 GPU, device-time
      - 1 GPU, CUDA graphs
      - 2 GPUs, host (exchange)
    * - mixed
      - 84,400
      - 3.01
      - 2.39
      - 1.82
      - 6.12 (0.27)
    * - mixed
      - 542,400
      - 6.80
      - 6.21
      - 5.93
      - 8.90 (0.54)
    * - tube (``tube/all``)
      - 34,976
      - 3.22
      - 2.58
      - 1.53
      - 6.89 (0.19)

With contacts and ties two GPUs are slower than one in every case, also at 542,400
elements. The exchange itself takes 0.2-0.5 ms; the rest is the fixed cost of two
processes that run the increment from the host. **Use one GPU per run**, and divide a
model only when it does not fit in the memory of one GPU. The device-time mode and CUDA
graphs of a decomposed run have not been timed on two full GPUs yet.

The exchange takes 2.0 ms and 5.3 ms of the two rows of the slices. The parts that are not divided
(shared nodes, search of the whole main surface, loop on the host) make a second GPU
useless for small models: at 84,400 elements it is slower.


Not covered
-----------

:func:`~crashproof.explicit.distributed.why_not` lists what stops a model, and
:class:`~crashproof.explicit.distributed.DistributedSolver` raises
``NotImplementedError`` with that list:

* unknown hooks in ``model.walls`` or ``model.rigid``, which may read or change nodes of other partitions;
* contacts other than the penalty interfaces;
* section forces (:class:`~crashproof.explicit.sections.Section`): a section adds the forces of single elements
  that lie in several partitions. Use the reaction of a support or the force of a rigid wall or body;
* :class:`~crashproof.explicit.vtk_out.VTKWriter`, which writes the solver of one process: use
  :class:`~crashproof.explicit.distributed.DistributedOutput`;
* :class:`~crashproof.explicit.sensors.Controls`: put its items in ``model.monitors`` before the solver is
  created, and other monitors than sensors, ``StopCriteria`` and ``RestartWriter``;
* selective mass scaling together with massless springs, fasteners or cohesive interfaces;
* follower loads other than :class:`~crashproof.explicit.pressure.Pressure`;
* a preloaded state (:func:`~crashproof.explicit.handover.apply_state`) and the initial state of a
  deck (``/INISHE``, ``/INIBRI``, ...): element states, contact offsets and the first accelerations
  are set on the whole model. Run the hand-over in one process;
* models without a solid or shell block.
