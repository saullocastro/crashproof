Several GPUs: domain decomposition
==================================

:mod:`crashproof.explicit.distributed` runs one model of the general solver
in several processes, one device each, through ``torch.distributed``
(``gloo`` on the CPU, ``nccl`` on CUDA). This is the first step of it: solid
and shell blocks with supports, prescribed motions, nodal loads, initial
velocities, added masses and conventional mass scaling. Contact, rigid
bodies, ties and the other parts listed under `Not covered`_ are refused.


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
* Tet10M on CUDA, whose nodal masses are not summed in a fixed order.

The initial element constants come from such torch expressions for compiled blocks too.
They are therefore evaluated on the whole block and cut (``exact_setup=True``), which
needs the memory of one whole block at a time during the set-up. ``exact_setup=False``
avoids this and gives equality to round-off.


Not covered
-----------

:func:`~crashproof.explicit.distributed.why_not` lists what stops a model, and
:class:`~crashproof.explicit.distributed.DistributedSolver` raises
``NotImplementedError`` with that list:

* contacts, rigid bodies, ties, RBE2/RBE3, rigid walls and other hooks, also
  when all their nodes are in one partition;
* selective mass scaling and the nodal time step;
* follower loads (pressure);
* cohesive elements, beams, springs, and Tet4 with nodal pressure, which sum
  other quantities over the nodes;
* sensors and other monitors, restart files and CUDA graphs.
