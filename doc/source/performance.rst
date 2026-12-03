Performance
===========

All times are wall-clock times of complete runs or of measured increments.
Abaqus/Explicit ran with 8 threads on one CPU node; the solver with the fused
CUDA increment on one A100 80GB, see :doc:`gpu_notes` for MIG slices.


Full coupons against Abaqus/Explicit
------------------------------------

The coupons of :doc:`verification`, the whole step including damage:

.. list-table::
    :header-rows: 1

    * - Coupon
      - Elements
      - Abaqus/Explicit, 8 threads
      - Solver, one A100
      - Increments of the solver
      - Time per increment
      - Ratio
    * - UNC
      - 44,160
      - 23,174 s
      - 483 s
      - 203,662
      - 2.37 ms
      - 48
    * - OHC
      - 45,780
      - 20,406 s
      - 851 s
      - 367,053
      - 2.32 ms
      - 24
    * - NC
      - 47,200
      - 29,429 s
      - 912 s
      - 366,433
      - 2.49 ms
      - 32

The run of UNC in this table became non-finite at 87 % of its step and
continued to the end with non-finite values, so its time is not that of a
valid analysis. The runs repeated with the deletion of inverted elements
(:doc:`verification`) took 856 s (OHC) and 919 s (NC) on a full A100 80GB,
the same as before: the check costs nothing measurable. The valid UNC run
took 1594 s on a MIG slice (one seventh) of an A100, 14.5 times faster than
Abaqus/Explicit on 8 threads. The solver ran with a smaller increment than its UNC run
on the two other coupons, hence their larger number of increments; Abaqus
chooses its own increment, so the ratio compares the analyses, not the
cost of one increment.


Time per increment and batching
-------------------------------

On the open-hole coupon of the design study (45,780 elements, 52,250
nodes), the first 2000 increments, before damage:

.. list-table::
    :header-rows: 1

    * - Solver
      - Time per increment
      - Time for 203,663 increments
    * - torch reference, A100 80GB
      - 85 ms
      -
    * - fused, A100 80GB
      - 0.96 ms
      - 3.25 min

The fused solver needs 203,663 increments for this coupon at its stable
increment. Abaqus/Explicit, with 8 threads, ran the whole analysis of the same
deck in 235,668 increments of its own and 20,068 s, 85 ms per increment.

Batches of `B` copies of the same coupon concatenated into one model
(:doc:`batching`), fused solver on one A100 80GB, time per increment per
coupon:

.. list-table::
    :header-rows: 1

    * - `B`
      - 1
      - 2
      - 4
      - 8
      - 16
    * - ms per increment per coupon
      - 0.96
      - 0.79
      - 0.77
      - 0.75
      - 0.74

At `B = 16` a coupon costs 2.5 minutes before damage, about 30 % more
throughput than one coupon at a time.

On the CPU, the torch reference took 5.4 ms per increment on the block of
256 elements and 0.82 s per increment on a coupon, on one core; the CPU path
is meant for tests and development.
