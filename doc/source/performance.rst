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

Crash solver: device time and CUDA graphs
-----------------------------------------

Milliseconds per increment of the general explicit solver
(:class:`~crashproof.explicit.solver.CrashSolver`) on the mixed model of
``verif/crash/fused/time_mixed.py`` (hexahedra, shells, tied interfaces and
TYPE25 contact, with plastic flow and contact during the timed increments),
with reproducible sums (``set_deterministic``). *Default* is the mode with the
time increment on the host, *device time* keeps it on the GPU, and *graphs*
replays the device-time increment from CUDA graphs
(:mod:`~crashproof.explicit.step_graph`).

.. list-table::
    :header-rows: 1

    * - Model
      - Increments timed
      - Precision
      - Device
      - torch
      - Compiled, torch ties
      - Compiled, default
      - Compiled, device time (graphs off)
      - Compiled, graphs on
    * - mixed, 14,700 elements
      - 50 to 150
      - fp64
      - A100, MIG 1g.10gb
      - 49.4
      - 5.75
      - 2.93
      - 2.36
      - 1.67
    * - mixed, 84,400 elements
      - 50 to 150
      - fp64
      - A100, MIG 1g.10gb
      - 114
      - 9.57
      - 6.65
      - 6.07
      - 5.80
    * - mixed, 84,400 elements
      - 150 to 350
      - fp64
      - A100, MIG 1g.10gb
      - 116
      - 9.44
      - 6.42
      - 5.83
      - 5.56
    * - mixed, 14,700 elements
      - 50 to 150
      - fp64
      - A100 80GB, full
      - 49.9
      - 5.83
      - 2.76
      - 2.44
      - 1.29
    * - mixed, 84,400 elements
      - 50 to 150
      - fp64
      - A100 80GB, full
      - 53.7
      - 6.34
      - 3.18
      - 2.49
      - 1.89
    * - mixed, 84,400 elements
      - 150 to 350
      - fp64
      - A100 80GB, full
      - 53.8
      - 6.26
      - 3.15
      - 2.53
      - 1.84

Means of two runs in one job (torch and torch ties: one run), which differ by
less than 1 % on the slice and by up to 2 % on the full GPU. The compiled
contact exists in fp64 only. On the full A100 the small model is limited by
the kernel launches from Python, so the graphs nearly halve its increment; on
the slice the large model is limited by the kernels, and the graphs save 5 %.

:class:`~crashproof.explicit.fused_contact.FusedType25` updates its nodal
arrays in place, which leaves the graphs 5.2 MB per increment less to copy
back at 84,400 elements. The effect on the time is small. With graphs, the
version before took (rows in the order of the table) 1.68, 5.83 and 5.58 ms
on the slice and 1.29, 1.87 and 1.83 ms on the full GPU: a gain of at most
0.03 ms on the slice and none that can be measured on the full GPU.

The open-hole coupon of the previous section with the fused solver
(:class:`~crashproof.fused.FusedSolver`, ``verif/bench_fused.py``, 2000
increments before damage). Its increment is one compiled call, so there are no
CUDA graphs to switch on:

.. list-table::
    :header-rows: 1

    * - Model
      - Precision
      - A100, MIG 1g.10gb
      - A100 80GB, full
    * - coupon, 45,780 elements
      - fp64
      - 4.60 ms
      - 0.76 ms
    * - coupon, 45,780 elements
      - fp32
      - 3.23 ms
      - 0.61 ms
    * - coupon, 45,780 elements
      - mixed
      - 3.62 ms
      - 0.64 ms

These are the current code; the 0.96 ms (full) and 5.3 ms (slice) quoted
elsewhere are from an earlier version.

Shells with failure
~~~~~~~~~~~~~~~~~~~

Tensile strip with a central hole (``verif/crash/fused/time_shell_fail.py``;
100 x 40 mm, QEPH, 5 points), yielding during the timed increments, before
any element is deleted. *TAB1*: tabulated hardening with three rate
curves and :class:`~crashproof.explicit.failure.TabulatedFailure` (three
curves, element-size factor, fading). *Ductile*: Johnson-Cook hardening with
:class:`~crashproof.explicit.ductile.DuctileDamage`. Milliseconds per
increment of the whole solver, fp64; before, these materials ran in torch only:

.. list-table::
    :header-rows: 1

    * - Material
      - Shells
      - Device
      - torch
      - Compiled
      - Ratio
    * - TAB1
      - 3,920
      - CPU, 1 thread
      - 117
      - 11.1
      - 10.6
    * - TAB1
      - 3,920
      - CPU, 4 threads
      - 96.7
      - 4.84
      - 20.0
    * - Ductile
      - 3,920
      - CPU, 4 threads
      - 59.9
      - 8.56
      - 7.0
    * - TAB1
      - 8,828
      - A100, MIG 1g.10gb
      - 21.0
      - 1.74
      - 12.1
    * - Ductile
      - 8,828
      - A100, MIG 1g.10gb
      - 15.3
      - 1.77
      - 8.7
    * - TAB1
      - 35,284
      - A100, MIG 1g.10gb
      - 49.2
      - 3.20
      - 15.4
    * - Ductile
      - 35,284
      - A100, MIG 1g.10gb
      - 39.4
      - 3.33
      - 11.8

CPU: Xeon Gold 5218 (a node shared with other jobs), increments 60 to 100. GPU:
increments 60 to 120, reproducible sums off, without CUDA graphs. One run each.

Triangles, anisotropic sheets, foams and honeycombs
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The same script for the paths compiled next: the strip in ``ShellQEPH`` with anisotropic yield
(:class:`~crashproof.explicit.anisotropic.AnisotropicPlaneStress`) and in
``Shell3`` (``--tri``, two per quadrilateral), and a block pressed at one end
with :class:`~crashproof.explicit.foam.TabulatedFoam` and
:class:`~crashproof.explicit.foam.Honeycomb` (``--foam``). Milliseconds per increment of the
whole solver, fp64 (``verif/crash/fused/time_fused_more3.txt``):

.. list-table::
    :header-rows: 1

    * - Block, material
      - Elements
      - Device
      - torch
      - Compiled
      - Ratio
    * - ShellQEPH, Hill, Swift hardening
      - 3,920
      - CPU, 1 thread
      - 58.5
      - 18.4
      - 3.2
    * - ShellQEPH, Hill, Swift hardening
      - 3,920
      - CPU, 4 threads
      - 52
      - 7.82
      - 6.6
    * - ShellQEPH, Hill, Swift hardening
      - 8,828
      - A100, MIG 1g.10gb
      - 13.3
      - 1.75
      - 7.6
    * - ShellQEPH, Hill, Swift hardening
      - 35,284
      - A100, MIG 1g.10gb
      - 26.9
      - 3.08
      - 8.7
    * - ShellQEPH, Yld2000-2d, Swift-Voce hardening
      - 3,920
      - CPU, 1 thread
      - 259
      - 59.8
      - 4.3
    * - ShellQEPH, Yld2000-2d, Swift-Voce hardening
      - 3,920
      - CPU, 4 threads
      - 248
      - 20.7
      - 12
    * - ShellQEPH, Yld2000-2d, Swift-Voce hardening
      - 8,828
      - A100, MIG 1g.10gb
      - 80.1
      - 2.41
      - 33.3
    * - ShellQEPH, Yld2000-2d, Swift-Voce hardening
      - 35,284
      - A100, MIG 1g.10gb
      - 156
      - 5.58
      - 27.9
    * - Shell3, Johnson-Cook
      - 7,840
      - CPU, 1 thread
      - 53.6
      - 31.5
      - 1.7
    * - Shell3, Johnson-Cook
      - 7,840
      - CPU, 4 threads
      - 37.2
      - 9.57
      - 3.9
    * - Shell3, Johnson-Cook
      - 17,656
      - A100, MIG 1g.10gb
      - 12.9
      - 1.6
      - 8
    * - Shell3, Johnson-Cook
      - 70,568
      - A100, MIG 1g.10gb
      - 47.4
      - 2.78
      - 17.1
    * - Shell3, TAB1 (tabulated hardening and failure)
      - 7,840
      - CPU, 1 thread
      - 146
      - 17
      - 8.6
    * - Shell3, TAB1 (tabulated hardening and failure)
      - 7,840
      - CPU, 4 threads
      - 78.1
      - 5.84
      - 13.4
    * - Shell3, TAB1 (tabulated hardening and failure)
      - 17,656
      - A100, MIG 1g.10gb
      - 20
      - 1.88
      - 10.6
    * - Shell3, TAB1 (tabulated hardening and failure)
      - 70,568
      - A100, MIG 1g.10gb
      - 69.6
      - 3.87
      - 18
    * - Hex8RAxes, foam, three rate curves
      - 2,000
      - CPU, 1 thread
      - 47.3
      - 19.4
      - 2.4
    * - Hex8RAxes, foam, three rate curves
      - 2,000
      - CPU, 4 threads
      - 34.6
      - 7.37
      - 4.7
    * - Hex8RAxes, foam, three rate curves
      - 6,750
      - A100, MIG 1g.10gb
      - 14.1
      - 1.36
      - 10.4
    * - Hex8RAxes, foam, three rate curves
      - 54,000
      - A100, MIG 1g.10gb
      - 88.1
      - 3.76
      - 23.4
    * - Hex8RAxes, honeycomb, six curves
      - 2,000
      - CPU, 1 thread
      - 41.1
      - 14.5
      - 2.8
    * - Hex8RAxes, honeycomb, six curves
      - 2,000
      - CPU, 4 threads
      - 36.4
      - 5
      - 7.3
    * - Hex8RAxes, honeycomb, six curves
      - 6,750
      - A100, MIG 1g.10gb
      - 14.4
      - 1.36
      - 10.6
    * - Hex8RAxes, honeycomb, six curves
      - 54,000
      - A100, MIG 1g.10gb
      - 87.3
      - 3.7
      - 23.6
    * - Tet4, foam, three rate curves
      - 12,000
      - CPU, 1 thread
      - 65.4
      - 7.48
      - 8.7
    * - Tet4, foam, three rate curves
      - 12,000
      - CPU, 4 threads
      - 32.6
      - 3.36
      - 9.7

CPU: Xeon Gold 5218 (a node shared with other jobs), 20 increments (shells) or 40 (solids) after 60.
GPU: 40 (anisotropic) or 60 increments after 60, reproducible sums off, without CUDA graphs. One run each.
Yield functions with an iterative return gain most: torch iterates on batches of
unconverged points.

.. _performance-compiled-inventory:

What is compiled
----------------

The compiled versions (C++ on the CPU, CUDA on the GPU: one source, the same
coverage) of the blocks of the crash solver. A block is switched as a whole by
:func:`~crashproof.explicit.fused_shell.fuse_model`; what it cannot take
stays in torch, with the reason in the report of ``fuse_model`` and from
``why_not`` of :mod:`~crashproof.explicit.fused_shell`,
:mod:`~crashproof.explicit.fused_solid`, :mod:`~crashproof.explicit.fused_line` and
:mod:`~crashproof.explicit.fused_joint`.

.. list-table:: Element blocks
    :header-rows: 1
    :widths: 34 66

    * - Compiled
      - Torch only
    * - ``Shell4``, ``ShellQEPH``, ``Shell3``, ``Shell4FI``
      - ``Shell3`` with the time step on the damaged moduli; ``Shell4FI`` with layered sections or anisotropic sheets
    * - ``Hex8R``, ``Hex8RAxes``, ``TShell8``, ``Tet4``, ``Tet10M``, ``Penta6``
      - subclasses of them
    * - ``Cohesive8``
      - traction-separation laws other than ``BilinearTractionSeparation``
    * - ``Truss``, ``Beam``, ``FibreBeam``
      - ``QuadraticBeam``; released ends of a plastic ``Beam``, of one with ``twist_axial`` and of
        ``FibreBeam``
    * - ``Spring4``, ``Spring13``, ``Fasteners``, ``TiedType2Rupture``, ``CohesiveContact``
      - ``KJoint2``; ``Fasteners`` with a law of the user; ``CohesiveContact`` with another law than
        ``BilinearTractionSeparation``

.. list-table:: Materials and failure
    :header-rows: 1
    :widths: 40 30 30

    * - Material or failure model
      - Solid blocks
      - Shell blocks
    * - Elastic
      - compiled
      - compiled
    * - J2 Johnson-Cook, with or without adiabatic heating
      - compiled
      - compiled
    * - J2 with tabulated hardening (up to 16 rate curves)
      - compiled
      - compiled, with tension failure
    * - Anisotropic: Hill, Barlat 1989, Yld2000-2d
      - no such solid material
      - compiled, alone or in a FailureMaterial
    * - FailureMaterial with Johnson-Cook, ``TAB1``, Biquad, Cockcroft-Latham
        criteria
      - compiled on J2, one to six criteria
      - compiled on J2 and anisotropic, one to six criteria
    * - Forming limit (``FLDFailure``)
      - a shell criterion
      - compiled, alone or with others
    * - ``DuctileDamage``
      - compiled, one per material
      - compiled, one per material
    * - Two or more ``DuctileDamage``, more than six criteria
      - torch
      - torch
    * - FailureMaterial on hyperelastic, viscoelastic, foam or layered materials
      - torch
      - torch
    * - Hyperelastic (polynomial, Ogden, Arruda-Boyce), Prony series, Mullins
      - compiled, not on ``TShell8``; up to 10 terms (6 `D_i`)
      - no plane-stress version
    * - Tabulated foam, honeycomb (with material axes on ``Hex8RAxes``)
      - compiled on ``Hex8R``, ``Hex8RAxes`` and ``Tet4`` with
        ``pressure='element'``
      - no such shell material
    * - Layered sections: orthotropic, Tsai-Wu, PlyDamage, ccf3d plies
      - no such solid material
      - compiled, up to 32 points and four ply materials; Puck with
        ``method='search'`` in torch


.. _performance-cpu-abaqus:

CPU against Abaqus/Explicit
---------------------------

The same cases against OpenRadioss: :doc:`performance_openradioss`.

Both codes on the same cores of one socket of a node (two Xeon Gold 5218, one hardware thread per core), one run at a time, crashproof with its compiled blocks in double precision, Abaqus/Explicit 2021.HF9 with one
domain per core in single precision, its default, and in double. The clock covers the same interval of model time in both, after the first yield or contact, without start and output
(``verif/crash/cpu_abaqus/bench.py``). The codes ran in turn, each run on the cores that were quietest just before it. Other jobs used the node too (load 5 to 24, median 9), so their work on our cores was recorded with every run,
and runs with more than a tenth of a processor per core are left out, for both codes alike (212 of 599); they were up to 30 times slower. An asterisk marks a range above 10 % of the median.

The two codes choose different increments, so the last column is what counts: the time for the same model time. It is the product of the two columns before it.

.. list-table:: Milliseconds per increment on 8 threads: median (smallest-largest) of 4 runs
    :header-rows: 1

    * - Case
      - Abaqus single
      - Abaqus double
      - crashproof
      - Time per increment, crashproof / Abaqus single
      - Number of increments, crashproof / Abaqus
      - Same model time, crashproof / Abaqus single
    * - 46,656 C3D8R, elastic [#now]_
      - 4.37 (4.25-4.43)
      - 6.59 (6.53-6.7)
      - 3.95 (3.89-6.68)*
      - 0.90
      - 1.72
      - 1.56
    * - 46,656 C3D8R, plastic [#now]_
      - 5.65 (5.55-5.68)
      - 7.81 (7.65-7.9)
      - 5.49 (5.25-6.09)*
      - 0.97
      - 1.72
      - 1.67
    * - 6,000 C3D10M, plastic [#now]_
      - 2.15 (2.12-2.17)
      - 2.99 (2.97-3.03)
      - 2.58 (2.39-2.76)*
      - 1.20
      - 1.15
      - 1.38
    * - 10,000 S4R, 8 plies, Hashin damage
      - 1.28 (1.21-2.05)*
      - 1.95 (1.94-2.49)*
      - 1.89 (1.73-1.94)*
      - 1.48
      - 1.58
      - 2.32
    * - 48,000 C3D4, plastic [#now]_
      - 3.7 (3.7-3.82)
      - 4.57 (4.52-4.65)
      - 2.68 (2.62-4.3)*
      - 0.72
      - 1.65
      - 1.19
    * - 1,000 S4R, plastic
      - 0.199 (0.191-0.265)*
      - 0.213 (0.198-0.228)*
      - 0.338 (0.322-0.367)*
      - 1.70
      - 1.04
      - 1.77
    * - 40,000 S4R, elastic
      - 2.02 (2.01-2.08)
      - 3.43 (3.25-3.49)
      - 3.14 (2.9-3.57)*
      - 1.56
      - 0.97
      - 1.50
    * - 40,000 S4R, plastic
      - 5.85 (5.79-5.96)
      - 6.1 (5.99-6.27)
      - 6.98 (6.63-7.27)
      - 1.19
      - 0.97
      - 1.16
    * - 40,000 S4, elastic
      - 7.31 (6.97-16.9)*
      - 12.5 (12.4-24.7)*
      - 4.87 (4.65-6.34)*
      - 0.67
      - 1.11
      - 0.74
    * - 40,000 S4, plastic
      - 22.5 (22.3-22.7)
      - 23.7 (23.3-26.7)*
      - 14 (13.7-27.4)*
      - 0.62
      - 1.11
      - 0.69
    * - ten sheets of S4R in contact
      - 9.65 (9.41-17.7)*
      - 19.2 (11.5-22.2)*
      - 6.88 (6.38-8.96)*
      - 0.71
      - 0.93
      - 0.66
    * - two tied sheets of S4
      - 21.3 (20.9-31.5)*
      - 26.1 (25.6-26.8)
      - 9.27 (9.04-13.3)*
      - 0.44
      - 1.13
      - 0.49

.. list-table:: Milliseconds per increment on 1 thread: median (smallest-largest) of 3 to 4 runs
    :header-rows: 1

    * - Case
      - Abaqus single
      - Abaqus double
      - crashproof
      - Time per increment, crashproof / Abaqus single
      - Number of increments, crashproof / Abaqus
      - Same model time, crashproof / Abaqus single
    * - 46,656 C3D8R, elastic [#now]_
      - 18.5 (18.5-18.6)
      - 28.1 (27.8-28.3)
      - 15.4 (14.8-15.4)
      - 0.83
      - 1.72
      - 1.43
    * - 46,656 C3D8R, plastic [#now]_
      - 24.7 (24.6-24.8)
      - 33.2 (32.7-33.4)
      - 19.7 (18.9-19.8)
      - 0.80
      - 1.72
      - 1.37
    * - 6,000 C3D10M, plastic [#now]_
      - 9.17 (9.17-9.21)
      - 12.9 (12.8-13)
      - 10.4 (10.3-10.6)
      - 1.13
      - 1.15
      - 1.31
    * - 10,000 S4R, 8 plies, Hashin damage
      - 8.06 (7.07-8.33)*
      - 12.9 (12.8-12.9)
      - 10.7 (9.4-11)*
      - 1.32
      - 1.58
      - 2.09
    * - 48,000 C3D4, plastic [#now]_
      - 17.5 (17.4-17.6)
      - 20.5 (20.3-20.5)
      - 8.9 (8.65-8.91)
      - 0.51
      - 1.65
      - 0.84
    * - 1,000 S4R, plastic
      - 0.971 (0.967-0.98)
      - 0.938 (0.901-0.957)
      - 1.09 (1.02-1.1)
      - 1.13
      - 1.04
      - 1.17
    * - 40,000 S4R, elastic
      - 14.2 (12.5-14.3)*
      - 24.2 (22.8-27)*
      - 18.9 (18.6-19.6)
      - 1.33
      - 0.97
      - 1.29
    * - 40,000 S4R, plastic
      - 44.1 (42.7-45.3)
      - 46.6 (44.6-53.3)*
      - 45.3 (45.1-46.6)
      - 1.03
      - 0.97
      - 1.00
    * - 40,000 S4, elastic
      - 50.1 (49.9-53.9)
      - 91.6 (90.8-92.9)
      - 27.2 (27.1-27.6)
      - 0.54
      - 1.11
      - 0.60
    * - 40,000 S4, plastic
      - 168 (166-172)
      - 181 (178-187)
      - 94.9 (93.8-97.7)
      - 0.57
      - 1.11
      - 0.63
    * - ten sheets of S4R in contact
      - 51.8 (50.7-53.4)
      - 65.6 (64.6-66)
      - 33.9 (31.9-36.8)*
      - 0.65
      - 0.93
      - 0.61
    * - two tied sheets of S4
      - 102 (99.5-110)
      - 146 (145-160)*
      - 52.1 (50.1-53.2)
      - 0.51
      - 1.14
      - 0.58

.. [#now] The rows of the solids were measured again in January 2027, after all of them went into the vector loops and ``C3D10M`` got the closer bound of its step, three runs of each code in turn. Three other jobs kept the node at a load of 25 on
   32 cores all the time, so every run on 8 threads had foreign work on its cores or their second threads and none is left out. All times are longer than in the other rows (Abaqus 1.2 to 1.9 times those measured before): compare within a row only.

**Where Abaqus is faster, and why.** For the same model time: for ``C3D8R`` (1.6 to 1.7 times the time of Abaqus in single precision on 8 threads, 1.4 on one), ``C3D10M`` (1.4, 1.3), ``C3D4`` on 8 threads (1.2; on one thread crashproof takes 0.84), the laminate, the small model and
``S4R``, flowing ``S4R`` on one thread excepted, where both take the same time. An increment of ``C3D8R`` and ``C3D4`` itself is no longer slower than in Abaqus: what is left there is the number of increments. Number and time of the increments are measured; what Abaqus does inside is known
only from its documentation.

- **Time step of solids and laminates: the larger cause for each of them.** crashproof makes 1.72 times as many increments for ``C3D8R``, 1.65 for ``C3D4``, 1.15 for ``C3D10M`` (2.15 with its old step) and 1.58 for the laminate. ``Hex8R`` takes the length of
  Flanagan and Belytschko (1981), `V/\sqrt{2\sum|\boldsymbol b_I|^2}`, which is `h/\sqrt 3` for a cube; the step of Abaqus is that of `h` within 1 %, with the same factor 0.9 and bulk viscosity. The tetrahedra have Cauchy-Schwarz bounds
  (:doc:`solids`), and the laminate the thickness-weighted `A_{11}` of its plies without their angles (:doc:`composites`). Closer bounds exist as an option, off by default (:ref:`closer-time-step`), see the table below. The rest is not in the single element, whose exact
  frequency the option takes for ``C3D8R`` and ``C3D4``; we suppose that it is the global estimate that the documentation of Abaqus describes.
- **Precision.** The blocks of the crash solver exist in double precision only. On one thread single precision makes an increment of Abaqus 1.3 to 1.8 times faster for ``C3D8R``, ``C3D10M``, the laminate and elastic
  shells, 1.2 times for ``C3D4`` and hardly for flowing shells. Against its double precision crashproof needs 0.3 to 0.97 of the time per increment on one thread and up to 1.14 on eight, in all cases but the small one. In the coupon solver single precision gains nothing on the CPU
  (``verif/crash/cpu_abaqus/precision.py``: ``fp64`` 21-24, ``fp32`` 30-33 ms), because its loops take one element at a time; it can pay only where it doubles the lanes of a vector.
- **Threads.** From one to eight threads crashproof gains a factor of 4.8 to 6.8 in the shells and sheets with 10,000 elements or more, Abaqus 4.8 to 7.5, and more than crashproof in all of them but the tied sheets. On the loaded node the solids gained 3.3 to 4.0, those of Abaqus 4.2 to 4.7. This is why the ratios on eight threads are
  the worse ones, most of all for the tetrahedra. Which part of the increment stays behind was not examined.
- **Geometry of S4R.** ``Shell4`` computes its geometry, hourglass control and forces one element at a time; only the plastic points go through a vector loop. An elastic increment of 40,000 elements on one thread spends 16.1 of its 18.8 ms in these loops, where Abaqus needs 14.2 ms for everything.
- **Small models.** With 1,000 elements on 8 threads the loops over the elements take 0.15 of 0.31 ms, those over the nodes, on one thread below 4,096 nodes, 0.07 and the calls from Python 0.08; the last two alone are three quarters of the whole increment of Abaqus (0.20 ms).

.. list-table:: Standard step / option
    :header-rows: 1

    * - Case
      - Increment over that of Abaqus
      - ms per increment, 8 threads
      - 1 thread
      - Same model time over Abaqus single, 8 threads
      - 1 thread
    * - 10,000 S4R, 8 plies, Hashin damage
      - 0.63 / 0.85
      - 1.89 / 1.87
      - 10.7 / 10.4
      - 2.32 / 1.71
      - 2.09 / 1.51

The solids, measured with those of the tables above:

.. list-table:: Same model time over Abaqus single, 8 threads / 1 thread
    :header-rows: 1

    * - Case
      - Increment over that of Abaqus, standard / closer bound / assembled mesh
      - Standard step
      - Closer bound (default of C3D10M)
      - Assembled mesh (``set_global_step``)
    * - 46,656 C3D8R, elastic
      - 0.58 / -- / 0.89
      - 1.56 / 1.43
      - --
      - 1.55 / 0.98
    * - 46,656 C3D8R, plastic
      - 0.58 / -- / 0.89
      - 1.67 / 1.37
      - --
      - 1.20 / 0.95
    * - 6,000 C3D10M, plastic
      - 0.47 / 0.87 / 1.15
      - 1.99 / 1.76
      - 1.38 / 1.31
      - 1.45 / 1.03
    * - 48,000 C3D4, plastic
      - 0.61 / -- / 1.00
      - 1.19 / 0.84
      - --
      - 0.81 / 0.54

The closer bound pays for ``C3D10M`` and the laminate. The increment of the assembled mesh pays in these blocks without contact, less on 8 threads, where its estimates share the loaded cores. In crushes with contact it saves no time: with 8 threads
a sliding impact took 14 to 15 s with it and 13 to 16 s without, a plate with erosion 27 to 34 s and 19 to 21 s (:ref:`global-time-step`).

Abaqus is not faster for fully integrated shells (``S4``), flat or tied, nor for sheets in contact.

**Two causes repaired** since the last comparison, at the same bits or to round-off (:ref:`compiled-vector-loops`): the rotation of the corotational ``Hex8R`` was iterated up to eight times where three or four are
enough, and the points of ``Shell4`` filled five of eight lanes. "Before" and "now" ran in turn in the same session. The cases that the changes do not touch differ by -9 to +6 % in it, so the gains
on 8 threads are not much above the scatter. On one thread, runs of the two versions right after each other gave 18, 10 and 14 % for the first three rows.

.. list-table:: Milliseconds per increment on 8 / 1 threads
    :header-rows: 1

    * - Case
      - Before
      - Now
      - Change
    * - 46,656 C3D8R, elastic
      - 3.8 / 21.1
      - 3.34 / 18.4
      - -12 % / -13 %
    * - 46,656 C3D8R, plastic
      - 4.61 / 26.2
      - 4.1 / 24.3
      - -11 % / -7 %
    * - 40,000 S4R, plastic
      - 8.07 / 52.7
      - 6.98 / 45.3
      - -13 % / -14 %
    * - 1,000 S4R, plastic
      - 0.36 / 1.22
      - 0.338 / 1.09
      - -6 % / -11 %

**F-28 section** of the drop test in :doc:`explicit_verification` (152,161 S4, 176,411 nodes, general contact, ties; data CC-BY-4.0, DOI 10.5281/zenodo.7724227), measured earlier in December 2026 on 8 threads and
not repeated here: 30.5 ms per increment in early flight, Abaqus 42.7 (single) and 66.4 (double), with 0.94 of its increment, so 0.76 of its time; 32.2 ms in the crush, timed from a restart, where Abaqus
cannot start. Of the 30.5 ms the shells take 20.4, the nodes 4.3, the ties 3.0, the contacts 1.3, penalty ties and gravity 1.1.
