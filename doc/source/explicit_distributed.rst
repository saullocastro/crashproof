Several GPUs: domain decomposition
==================================

:mod:`crashproof.explicit.distributed` runs one model of the general solver
in several processes, one device each, through ``torch.distributed``
(``gloo`` on the CPU, ``nccl`` on CUDA). It covers solid and shell blocks with
supports, prescribed motions, nodal loads, initial velocities, added masses,
conventional mass scaling, rigid bodies (the torch
:class:`~crashproof.explicit.rigid.RigidBody`) and rigid walls of the four
shapes. Contact, ties and the other parts listed under
`Not covered`_ are refused.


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
switches the blocks to their compiled versions. Under ``torchrun`` or Slurm
call ``torch.distributed.init_process_group`` instead of ``spawn``. Creating
the solver, stepping it, and
:meth:`~crashproof.explicit.distributed.DistributedSolver.energies`,
:meth:`~crashproof.explicit.distributed.DistributedSolver.gather_nodal` and
:meth:`~crashproof.explicit.distributed.DistributedSolver.gather_elements` are
collective: all processes call them.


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

**Rigid bodies and rigid walls.** The force and moment of a body and the
impulse of a wall are sums over nodes of several partitions. To give the last bits
of one process, the processes share the terms and not the partial sums: the
nodes of all bodies and walls (:class:`~crashproof.explicit.distributed.SharedNodes`)
are collected in every process, which runs the unchanged operations of
:class:`~crashproof.explicit.rigid.RigidBody` and
:class:`~crashproof.explicit.rwall.RigidWallPlane` on them. Bodies and walls are
therefore in the same state in every process (``solver.shared.rigid``,
``solver.shared.walls``). The exchange is 33 numbers per such node and increment;
restrict the secondary nodes of a wall to those that can reach it. These models
run without the device-time mode.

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

Two cases are equal to round-off only:

* interface nodes at the doubled corner of a triangle written as a quadrilateral;
* torch blocks, whose matrix products over the whole block round by the position
  of the element.

The initial element constants come from such torch expressions for compiled blocks too.
They are therefore evaluated on the whole block and cut (``exact_setup=True``), which
needs the memory of one whole block at a time during the set-up. ``exact_setup=False``
avoids this and gives equality to round-off.


Time per increment
------------------

Mixed model of ``verif/crash/distributed/time_distributed.py`` (compiled blocks; ties
and contact of the benchmark of :doc:`performance` removed, so the times are not
those of its tables), A100 80 GB PCIe, both GPUs in one node, ``nccl``:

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
      - not covered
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


Not covered
-----------

:func:`~crashproof.explicit.distributed.why_not` lists what stops a model, and
:class:`~crashproof.explicit.distributed.DistributedSolver` raises
``NotImplementedError`` with that list:

* contacts, compiled rigid bodies, ties, RBE2/RBE3 and hooks other than rigid walls, also
  when all their nodes are in one partition;
* selective mass scaling and the nodal time step;
* follower loads (pressure);
* cohesive elements, beams, springs, and Tet4 with nodal pressure, which sum
  other quantities over the nodes;
* sensors and other monitors, restart files and CUDA graphs.
