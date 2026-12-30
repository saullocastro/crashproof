GPU notes
=========

These notes collect what matters when the fused solver runs on NVIDIA GPUs.
All runs so far used A100 GPUs, either a whole A100 80GB or a
Multi-Instance GPU (MIG) slice of an A100.


Architecture list and where the module is built
-----------------------------------------------

The CUDA module is compiled for ``sm_80`` (A100). :mod:`crashproof.ext_build` sets
``TORCH_CUDA_ARCH_LIST=8.0`` when the variable is not set. Without it, torch
derives the architecture from the GPUs it sees, and a module compiled on a
machine without a GPU (e.g. a login node) would get different flags from one
compiled on a GPU node, so torch would rebuild it there. With a fixed list
the module is built once, without a GPU, and reused by every job. For
another GPU generation, set ``TORCH_CUDA_ARCH_LIST`` and change the
``-arch`` flag in ``crashproof/ext_build.py``.

The module needs ``ninja`` in the Python environment and ``nvcc`` (version
12.1 was used); the CPU module needs a C++17 compiler with OpenMP.

``nvcc`` contracts products and sums into fused multiply-adds by default.
This changes the rounding against the host build but not the accuracy; set
``FEX_NOFMAD`` to build with ``-fmad=false`` when a bit-for-bit comparison
with the host or with the Fortran material is wanted.


Build time of the CUDA modules
------------------------------

Most of the time of a CUDA build goes into the torch headers, not into the
kernels: on hpc12 a trivial kernel takes 33 to 47 s through ``nvcc`` alone
and 730 to 1166 s once ``torch/extension.h`` is included. The solid module
is therefore split into translation units that never see torch:
``fex_solid_k3d.cu`` (hexahedra, cohesive, thick shells, the nodal gathers)
and one unit per kind of the point kernel, ``fex_solid_kpt4.cu``,
``fex_solid_kpt10.cu`` and ``fex_solid_kpt6.cu`` (from the template in
``fex_solid_kpt.cuh``). They are called through the plain launch functions
of ``fex_solid_launch.h``. The binding ``fex_solid_cuda.cpp`` is compiled
by the host compiler with the light ATen headers (``FEX_TORCH_LIGHT``) and
passes the current stream. ``ninja`` compiles the five units in parallel.
The arithmetic of the kernels is unchanged (the fixed-step and device-time
variants of a kernel are merged; the step is read from the device when
given). The CPU module is not touched and its results
are bitwise the same. On CUDA, ``verif/crash/fused/bitwise_solid.py --device
cuda`` (397 cases, 200 increments) finds the hexahedra, pentahedra, thick
shells and cohesive elements bitwise the same; 55 tetrahedron cases differ at
round-off (displacements by at most 6.5e-12 relative), most likely because
``nvcc`` contracts a few products into fused multiply-adds differently once
the tetrahedron point kernels sit in their own units.

Built from scratch on two CPU cores of a DelftBlue GPU node, the solid
module takes 44 s instead of 455 s (job ``g3_gpu_2207896``).

The shell, contact and rigid modules are split in the same way: bindings
``fex_shell_cuda.cpp``, ``fex_shell4fi_cuda.cpp``, ``fex_contact_cuda.cpp`` and ``fex_rigid_cuda.cpp``;
kernels ``fex_shell_k0.cu`` to ``fex_shell_k3.cu`` (one per section kind,
from ``fex_shell_k.cuh``), ``fex_shell_fi_k.cu``, ``fex_contact_k.cu`` and ``fex_rigid_k.cu``
(added later: ``fex_line_cuda.cpp`` and ``fex_line_k.cu`` for the line elements, ``fex_contact7_k.cu`` for the pair
kernels of TYPE7, which belong to the contact module and are not in the times below);
launch functions in ``fex_*_launch.h``. Built from scratch on two CPU cores of
the same DelftBlue GPU node, in one job (``bs_gpu_2208781``; the old modules
were built last, with the torch headers partly in the file cache):

.. list-table::
    :header-rows: 1

    * - Module
      - One unit with torch
      - Split
    * - shell
      - 467 s
      - 51 s
    * - contact
      - 360 s
      - 10 s
    * - rigid and tied
      - 134 s
      - 7 s

The base module (coupon solver) and its fp32 and mixed builds are split too:
binding ``fex_cuda.cpp``; kernels ``fex_cuda_kn.cu`` (nodes), ``fex_cuda_kg.cu`` (all
elements, any material), ``fex_cuda_ko.cu``, ``fex_cuda_kj.cu``, ``fex_cuda_kc.cu`` (one material
kind each: any other, J2, ccf3d) and ``fex_cuda_ks.cu`` (ccf3d plane search); launch
functions in ``fex_cuda_launch.h``. A ``__constant__`` variable belongs to one
translation unit, so each kernel unit has a copy of the material table
(``fex_cuda_mats.cuh``) and ``set_mats`` fills all of them. From scratch on two CPU
cores of DelftBlue:

.. list-table::
    :header-rows: 1

    * - Module
      - One unit with torch (CPU node, jobs ``2215624`` to ``2215626``)
      - Split (GPU node, job ``2215627``)
      - Split (that CPU node, job ``2215748``)
    * - base, fp64
      - 525 s
      - 60 s
      - 35 s
    * - base, fp32
      - 525 s
      - 50 s
      - 17 s
    * - base, mixed
      - 525 s
      - 43 s
      - 13 s

The old modules were built at the same time, the split ones one after the other
with the torch headers partly in the file cache (on the GPU node the fp64 module
came first). All seven CUDA modules together,
``python -m crashproof.ext_build --cuda``, take 93 s on that CPU node; the three
base modules are loaded in 1.4 s when they are current.

The results of all these modules are bitwise those of the old ones (``bitwise_shell.py
--device cuda``, ``bitwise_build.py --device cuda``). The kernel units take 2 to 8 s each; the rest is the binding. A module that is
current is loaded in less than half a second (:doc:`implementation`).


What keeps the host waiting
---------------------------

A GPU runs an increment fast only when the host does not wait for a result in
between. Since the loads, prescribed motions, rigid walls, damping, pretension, sensors and
conventional mass scaling are evaluated on the device, a model with them can run
in the device-time mode, which is the default on CUDA when the model
supports it (:ref:`compiled-device-time`). What still makes the host wait:

* a sensor without delay that switches a contact or stops the run, and a limit of the energy error or of the time increment in
  :class:`~crashproof.explicit.sensors.StopCriteria`: one wait per increment. A sensor that switches a load or a prescribed motion costs none, and one with ``tmin``
  or ``tdelay`` only a few (:ref:`compiled-device-time`);
* a monitor of the user that reads the time, a sensor or the energies in every increment;
* output by time (``hist_dt``), which reads the time every
  ``device_check_every`` increments;
* the search of the contacts (TYPE7, TYPE24 and TYPE25 alike), once per increment, for its flags.

All amplitudes of a model are evaluated together, so many loads with
different amplitudes cost about as much as one. With CUDA graphs the
operations are launched as one unit; ``verif/crash/fused/time_devloads.py`` measures
the three modes for each kind of load.


Full A100 and MIG slices
------------------------

A MIG slice ``1g.10gb`` has one seventh of the compute units of an A100.
Times per increment of the fused and torch solvers, same deck on the same
slice or GPU, before damage:

.. list-table::
    :header-rows: 1

    * - GPU
      - Model
      - Fused
      - Torch reference
    * - A100, MIG 1g.10gb
      - notched strip, 4608 elements
      - 0.57 ms
      - 36 ms
    * - A100, MIG 1g.10gb
      - open-hole coupon, 45,780 elements
      - 5.3 ms
      - 195 ms
    * - A100 80GB
      - open-hole coupon, 45,780 elements
      - 0.96 ms
      - 85 ms

On the slice a coupon of about 200,000 increments takes about 18 minutes;
on a full A100 a few minutes before damage, and 8 to 15 minutes for the
whole analysis with damage, see :doc:`performance`. On a shared cluster
slices are often available sooner than full GPUs, which can outweigh their
lower speed for single coupons; for many coupons, batches on full GPUs give
the highest throughput (:doc:`batching`).

The whole coupon analyses with damage (44,160 to 47,200 elements) averaged
2.3 to 2.5 ms per increment on a full A100, against 0.96 ms for the elastic
start of a coupon of similar size. The increase most likely comes from the
fracture-plane search of ``ccf3d``, which runs only at points whose bound
exceeds their thresholds and makes the threads of a warp diverge; it has not
been profiled.
