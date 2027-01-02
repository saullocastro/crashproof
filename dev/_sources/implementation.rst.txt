Torch reference and compiled code
=================================

Both solvers are written twice. The first version uses vectorised torch
operations over all elements and points. It is the reference: short, readable,
and it runs on the CPU or a GPU. The second is C++ compiled for the CPU (OpenMP)
and for CUDA from the same source, with one thread per element or node. It is
the version for production runs. Both use double precision and give the same
result to round-off.

The rules for the pair are:

* a new formulation is written in torch first, and verified there;
* the compiled version is a port of the torch code, checked against it from the
  same state, increment by increment;
* the compiled code sums the forces into the nodes in a fixed order, without
  floating-point atomics, so two runs on the same device give the same bits;
* what the compiled code does not cover stays in torch, and the reason is
  reported, never silently replaced.

A rerun or a restart of a compiled model can therefore be compared bit for bit
with the original on the same device. Different devices, and torch against
compiled code, agree to round-off.


General solver
--------------

Compiled objects
~~~~~~~~~~~~~~~~

The compiled blocks, contact, rigid bodies and ties are subclasses of the torch
objects, with the same parameters and state. Three functions switch a model in
place, before the solver is created:
:func:`~crashproof.explicit.fused_shell.fuse_model` (shells, solids and cohesive
elements), :func:`~crashproof.explicit.fused_contact.fuse_contacts` (Type7, Type24 and
Type25) and
:func:`~crashproof.explicit.fused_rigid.fuse_rigid` (rigid bodies and, with
``ties=True``, TYPE2 ties). The increment, the output and the restart files do
not change. :doc:`compiled_blocks` lists what is covered.

Device-time mode
~~~~~~~~~~~~~~~~

In the usual mode the host reads the time increment back from the GPU at every
step and waits for it. In the device-time mode of
:class:`~crashproof.explicit.solver.CrashSolver` (``device_time``) the time, the
increment and the energies stay on the GPU, and the host only queues work. It is
on by default on CUDA when the model supports it, and off on the CPU and for a
model with contacts and three or more ties, which is slower in it so far;
:meth:`~crashproof.explicit.solver.CrashSolver.device_time_support` returns
whether it does, and why not. The model must have all its blocks, contacts, rigid
bodies and ties compiled. Loads, prescribed motions, pressure loads, gravity,
rigid walls, damping, pretension, sensors and conventional mass scaling are evaluated on the device.
:ref:`compiled-device-time` lists what is covered and what is not.

With ``cuda_graph=True`` the phases of the device-time increment are captured
once as CUDA graphs and replayed (:mod:`crashproof.explicit.step_graph`). This
reduces the launch cost, which matters for small models. It is off by default.
Times are in :doc:`performance`.

Determinism
~~~~~~~~~~~

The compiled shells, contact and rigid bodies, the torch contact
forces, the nodal time step and the pressure loads sum without floating-point
atomics (sorts and segmented sums, or gathers). The scatter additions of the
torch element blocks and of the nodal masses use ``index_add_``, which on a
GPU adds with atomics: on the CPU a run is reproducible bit for bit, on a
GPU two identical runs differ in the last bits of the nodal masses already,
and in a crash run (damage, deletion, contact) the difference grows (on the
composite tube, about 10 % in absorbed energy and deleted shells).
:func:`~crashproof.explicit.determinism.set_deterministic` (or
``FEX_DETERMINISTIC=1``; off by default) replaces these sums on CUDA tensors
by sorted segmented sums; it changes nothing on the CPU. It stays off by
default because of its cost with torch blocks on CUDA (A100 MIG 1g.10gb,
``verif/crash/layer_contact/det_cost.py``): torch Shell4 plates with Type7
contact +12 % (3,200 shells) and +5 % (9,800), with a cohesive contact +28 %
and +36 % per increment; torch composite tube +1.4 %, compiled tube 0 %.
The cohesive contact, tied interface and mass scaling are covered. The restart files
are exact on a given device (:doc:`explicit_output_control`).


Coupon solver
-------------

:class:`crashproof.solver.Solver` is the torch reference and
:class:`.FusedSolver` the compiled one. The whole increment is compiled,
``csrc/fex_core.h``, and many increments run per call from Python.

The torch reference
~~~~~~~~~~~~~~~~~~~

:meth:`crashproof.solver.Solver.step` follows the order of the chapters on
the theory: the predictor of the nodal velocities and displacements
(:doc:`explicit_integration`), the gradients on the end and midpoint
configurations, the strain increments with the mean-dilatation correction
(:doc:`c3d8_element`), for each material group the frames and the stress
update (:doc:`kinematics_frames`, :doc:`materials`), the deletion flags
(:doc:`element_deletion`), the bulk viscosity (:doc:`bulk_viscosity`), the
element forces, their assembly with ``index_add_``, the accelerations,
reactions and energies (:doc:`energies`). Arrays have the shapes
``(ne, 8, ...)`` of elements by points, or ``(nn, 3)`` of nodes. The
materials are called once per group with the points of all its elements,
through the interface of :doc:`materials`, so a new material only needs a
vectorised ``update``.

Each torch operation is a separate kernel, with its intermediate tensors
written to and read from memory between kernels. On an A100 the torch
increment of an open-hole coupon took 85 ms, against 0.96 ms for the fused
one, see :doc:`performance`.


The fused increment
~~~~~~~~~~~~~~~~~~~

``csrc/fex_core.h`` writes the increment as three routines in plain C++,
compiled for the host and, with ``__host__ __device__``, for CUDA:

* ``node_predict``, one thread per node: the half-step velocity, the
  displacement increment and the new displacement of :eq:`ei-cd` and
  :eq:`ei-presc`;
* ``element``, one thread per element: the whole element of
  :doc:`c3d8_element`, the frames, the material update of each of the eight
  points in sequence, the deletion rules, the internal energy, the bulk
  viscosity and the 24 element forces, written to the element's own slot of
  an ``(ne, 24)`` array; a deleted element writes zeros and returns;
* ``node_force``, one thread per node: the internal force, the
  acceleration, the reaction and the external work of the node.

The material routines are the C++ versions of the four materials of
:doc:`materials`; ``ccf3d`` is the scalar port ``csrc/ccf3d.cuh``. The
element routine keeps its arrays in registers and local memory: the
CUDA build of the element, with ``ccf3d``, uses 112 registers per thread on
``sm_80``.

**Deterministic gather.** Summing element forces into nodes with atomic
additions would make the result depend on the order in which threads
finish, so two runs on the GPU would differ in the last bits and, through the
damage snaps, possibly in the solution path. Instead each node gathers the
forces of its elements in a fixed order, through a compressed list built
once by :class:`.FusedSolver`: ``node_ptr[n]`` to ``node_ptr[n+1]`` index
``node_adj``, which holds the offsets ``24 e + 3 a`` of the node in the force
slots of its elements, sorted by element. The result is the same in every run
and on every number of threads.

**Material constants.** The constants of up to four materials (type, frame,
Lamé constants, yield stress, orthotropic stiffness, and the ``ccf3d``
properties with their derived constants and the trigonometric tables of the
plane-search grid) are packed once into a table, ``set_mats``. In the CUDA
build it lives in constant memory, which is cached and broadcast when the
threads of a warp read the same address, as they do for elements of the
same material. All points carry 31 state variables, the largest number over
the materials.

**Many increments per call.** ``advance(n)`` runs `n` increments in a
loop on the host: for each, it computes the amplitude and its second
derivative, then launches the three kernels on the current CUDA stream (or
runs three OpenMP loops on the CPU). Nothing is copied back to the host in
between, so the GPU runs the increments back to back. The increment `\Delta
t` is fixed; :meth:`.FusedSolver.advance_to` advances the whole number of
increments up to an output time and shortens the last increment of the step.
The state stays in flat device tensors; :meth:`.FusedSolver.sync` copies it
into the per-group views and sums the energies only when an output is
written.

**Set-up.** :class:`.FusedSolver` derives from the torch solver and reuses
its set-up: mass, mass scaling, wave speeds, stable increment, material
groups and initial state. Only the increment differs, so the two solvers
start from identical data.


Agreement of the two implementations
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The fused increment was compared with the torch reference with
``verif/fused_check.py`` (largest relative differences after `n`
increments, same deck, same device):

.. list-table::
    :header-rows: 1

    * - Device
      - Model
      - Increments
      - Displacement
      - Stress
      - State variables
    * - CPU
      - block, 256 elements
      - 2000
      - 2e-15
      - 8e-15
      - --
    * - CPU
      - notched strip, 4608 elements
      - 300
      - --
      - 9e-15
      - 1e-12
    * - A100 (MIG slice)
      - notched strip
      - 300
      - 1.5e-15
      - 5.9e-15
      - 8e-13
    * - A100 (MIG slice)
      - open-hole coupon, 45,780 elements
      - 200
      - 2e-15
      - 3.8e-14
      - 6e-11

Reactions and energies agreed to ten digits on the CPU, and the reactions,
energies and deletion flags were equal on the GPU; a full A100 gave the same
agreement as the MIG slice. The differences come from the different order of
the floating-point operations (e.g. the torch ``einsum`` against the loops
of the element routine) and are amplified in the state variables of
``ccf3d`` by its plane search. The output of a coupon run on the fused path
equals that on the torch path to 1e-15 (notched strip, 314 increments, CPU).


Building the extension
----------------------

The extensions are compiled on first use by :mod:`crashproof.ext_build`
(``torch.utils.cpp_extension.load``, just-in-time, with ``ninja``). For the
increment of the coupon solver:

* CPU: ``csrc/fex_cpu.cpp`` and ``csrc/fex_cpu_loops.cpp`` with ``-O3 -std=c++17 -fopenmp
  -DFEX_HAVE_CCF3D``;
* CUDA: ``csrc/fex_cuda.cpp`` and the kernel units ``csrc/fex_cuda_k*.cu`` with ``-O3 -std=c++17 -arch=sm_80 -lineinfo
  -DFEX_HAVE_CCF3D``, and ``-fmad=false`` when the environment variable
  ``FEX_NOFMAD`` is set.

The modules are cached in ``$FEX_BUILD_DIR/cpu`` and ``$FEX_BUILD_DIR/cuda``
(default ``~/.cache/crashproof_build``), those of the general explicit solver in
``shell_cpu``, ``solid_cpu``, ``contact_cpu``, ``rigid_cpu``, ``line_cpu``, the
same with ``_cuda``, and ``step_cpu`` (the loops over the nodes, CPU only). To build them before a run or a test job, with all its cores::

    python -m crashproof.ext_build --all

**Memory checks of the CPU kernels.** A build of its own with the sanitizer of undefined behaviour (null pointers, bounds, overflow) and checked indices of ``std::vector`` runs the tests at nearly normal speed; ``CXX`` has to be one word, so a script
gives the options to the compiler::

    printf '#!/bin/sh\nexec g++ -fsanitize=undefined -D_GLIBCXX_ASSERTIONS -g1 "$@"\n' > cxxub && chmod +x cxxub
    CXX=$PWD/cxxub FEX_BUILD_DIR=$PWD/build_ub UBSAN_OPTIONS=print_stacktrace=1 python -m pytest -s tests/test_contact_near.py

Look for ``runtime error`` in the output; the tests go on after one. Reads and writes beyond a tensor are found by ``valgrind --error-limit=no --log-file=vg.log python -m pytest ...`` with ``OMP_NUM_THREADS=1`` (about 25 times slower, after a minute
for the import of torch; the reports that count have a library ``fex_*_cpu.so`` in their first lines, those of torch and numpy do not matter). The address sanitizer does the same faster, but reserves 16 TB of addresses, which a machine with ``vm.overcommit_memory=2`` refuses.

**Units.** The torch headers dominate the build: ``torch/extension.h`` opens about
5,100 files, and on a network file system each one costs a round trip. Each CPU
module is therefore a binding with the light torch headers (``csrc/fex_torch.h``,
about 970 files) and kernel loops without any (``csrc/fex_*_loops*.cpp``, about 80
files), as on CUDA (:doc:`gpu_notes`). The arithmetic is not changed: the results
are bitwise those of the single units.

On hpc12 (home directory on NFS, 80 to 290 ms per file opened on a compute node)
a CPU module needed about 30 s of processor time, half of it to parse the torch
headers, but 11 to 69 minutes of wall time. Now the
kernel units take about 10 s each and the seven CPU modules together, built from
scratch by ``crashproof.ext_build`` on 4 cores, 3 to 8 minutes depending on the
node; modules that are current load in 4 to 7 seconds.

**Cache.** A module is loaded without calling ``ninja`` when the contents of its
sources and of the headers of ``csrc`` they include, the flags, the compiler, the
versions of torch, Python and CUDA, the path of the build directory and the
library itself are those recorded at the build (``stamp.json``). Otherwise the
units whose contents changed are compiled again, whatever their dates, and
``ninja`` checks the rest. A copy of a build directory at another path is
checked by ``ninja``, not trusted. While a process builds a module the others wait; the
lock of a killed job is taken over, by one of the waiting processes, after ten minutes without
a sign of life. Checked with batch jobs on hpc12: a job killed with ``qdel`` during the
build and two jobs waiting for its lock; two jobs that start at once.

If ``CXX`` is not set, the conda compiler ``x86_64-conda-linux-gnu-g++`` is used
when it is on the path. See :doc:`gpu_notes` for the architecture list.
