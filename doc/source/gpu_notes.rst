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
