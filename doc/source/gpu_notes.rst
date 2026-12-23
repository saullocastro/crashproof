GPU notes
=========

These notes collect what matters when the fused solver runs on NVIDIA GPUs.
All runs so far used A100 GPUs, either a whole A100 80GB or a
Multi-Instance GPU (MIG) slice of an A100.


Architecture list and where the module is built
-----------------------------------------------

The CUDA module is compiled for ``sm_80`` (A100). :mod:`crashproof.fused` sets
``TORCH_CUDA_ARCH_LIST=8.0`` when the variable is not set. Without it, torch
derives the architecture from the GPUs it sees, and a module compiled on a
machine without a GPU (e.g. a login node) would get different flags from one
compiled on a GPU node, so torch would rebuild it there. With a fixed list
the module is built once, without a GPU, and reused by every job. For
another GPU generation, set ``TORCH_CUDA_ARCH_LIST`` and change the
``-arch`` flag in ``crashproof/fused.py``.

The module needs ``ninja`` in the Python environment and ``nvcc`` (version
12.1 was used); the CPU module needs a C++17 compiler with OpenMP.

``nvcc`` contracts products and sums into fused multiply-adds by default.
This changes the rounding against the host build but not the accuracy; set
``FEX_NOFMAD`` to build with ``-fmad=false`` when a bit-for-bit comparison
with the host or with the Fortran material is wanted.


Build time of the solid module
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
module takes 44 s instead of 455 s (job ``g3_gpu_2207896``). The shell,
contact and rigid modules still have one ``.cu`` file each that includes
torch, and take 9 to 10 minutes each (shell 614 s, contact 549 s,
rigid 542 s); the same split would bring them down to about a minute.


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
