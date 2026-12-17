Torch reference and fused increment
===================================

The same increment is implemented twice. :class:`crashproof.solver.Solver`
writes it with vectorised torch operations over all elements and points; it
is the reference, short and readable, and runs on the CPU or a GPU.
:class:`.FusedSolver` replaces the increment by a compiled routine,
``csrc/fex_core.h``, which computes each element in one thread and runs many
increments per call from Python; it is the solver for production runs. Both
give the same result to round-off.


The torch reference
-------------------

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
-------------------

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
------------------------------------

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

The extension is compiled on first use by ``torch.utils.cpp_extension.load``
(just-in-time, with ``ninja``), see ``crashproof/fused.py``:

* CPU: ``csrc/fex_cpu.cpp`` with ``-O3 -std=c++17 -fopenmp
  -DFEX_HAVE_CCF3D``;
* CUDA: ``csrc/fex_cuda.cu`` with ``-O3 -std=c++17 -arch=sm_80 -lineinfo
  -DFEX_HAVE_CCF3D``, and ``-fmad=false`` when the environment variable
  ``FEX_NOFMAD`` is set.

The modules are cached in ``$FEX_BUILD_DIR/cpu`` and ``$FEX_BUILD_DIR/cuda``
(default ``~/.cache/crashproof_build``) and rebuilt only when a source changes. If
``CXX`` is not set, the conda compiler ``x86_64-conda-linux-gnu-g++`` is used
when it is on the path. See :doc:`gpu_notes` for the architecture list.
