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

Both codes on the same eight cores of one node (two Xeon Gold 5218, one hardware thread per core of one socket), one run at a time, Abaqus/Explicit
2021.HF9 with one domain per core, crashproof with its compiled blocks. The clock covers the same interval of model time in both, after the first yield or
contact, without start and output (``verif/crash/cpu_abaqus/bench.py``). Other jobs ran on the other cores of the node during all of the runs (load
7.0-15.8, median 8.8, eight of it ours), so the memory bandwidth was shared. "Before" is the state before the loops of :ref:`compiled-vector-loops`. The F-28 section is the
drop test of :doc:`explicit_verification` (152,161 S4, 176,411 nodes, general contact, ties; data CC-BY-4.0, DOI 10.5281/zenodo.7724227); its crush was timed from a restart, where
Abaqus cannot start, and Abaqus needed 43.0 ms (single) and 66.7 ms (double) per increment on average over its whole run.

The two codes choose different increments. So the last two columns matter as much as the time per increment: the increment of crashproof over that of
Abaqus, and the time for the same model time over that of Abaqus in single precision, its default.

.. list-table:: Milliseconds per increment on 8 threads, median (smallest-largest) of the repetitions
    :header-rows: 1

    * - Case
      - Abaqus single
      - Abaqus double
      - Before
      - Now
      - Increment over that of Abaqus
      - Now, same model time, over Abaqus single
    * - 1,000 S4R, plastic
      - 0.191 (0.19-0.194)
      - 0.197 (0.194-0.198)
      - 1.82 (1.81-1.85)
      - 0.316 (0.308-0.323)
      - 1.02
      - 1.62
    * - 46,656 C3D8R, elastic
      - 2.5 (2.36-3.17)
      - 3.52 (3.52-3.62)
      - 36.3 (36.1-36.7)
      - 3.44 (3.32-25.9)
      - 0.58
      - 2.37
    * - 46,656 C3D8R, plastic
      - 3.13 (3.06-4.99)
      - 4.53 (4.47-4.58)
      - 26.8 (26.6-27.5)
      - 4.04 (4.01-4.18)
      - 0.58
      - 2.22
    * - 40,000 S4R, elastic
      - 2.48 (2.01-2.78)
      - 4.26 (3.49-4.98)
      - 8.27 (8.17-10.9)
      - 2.91 (2.87-8.01)
      - 1.10
      - 1.07
    * - 40,000 S4R, plastic
      - 6.95 (6.04-8.19)
      - 7.16 (6.22-7.8)
      - 28.5 (28.4-933)
      - 7.62 (7.13-7.83)
      - 1.09
      - 1.00
    * - 40,000 S4, elastic
      - 7.7 (7.67-7.79)
      - 13.3 (13.3-17.3)
      - 8.84 (8.72-8.99)
      - 4.04 (3.87-4.22)
      - 0.96
      - 0.55
    * - 40,000 S4, plastic
      - 23.1 (23.1-24.1)
      - 24.7 (24.4-25.4)
      - 19.3 (19-19.4)
      - 14 (13.5-14.3)
      - 0.95
      - 0.64
    * - 10,000 S4R, 8 plies, Hashin damage
      - 1.26 (1.25-1.33)
      - 2 (1.9-2.06)
      - 5.83 (5.72-5.84)
      - 1.57 (1.41-1.65)
      - 0.67
      - 1.85
    * - 48,000 C3D4, plastic
      - 2.03 (1.99-2.25)
      - 2.38 (2.3-2.9)
      - 8.24 (8.1-8.47)
      - 3.31 (3.28-3.74)
      - 0.61
      - 2.69
    * - 6,000 C3D10M, plastic
      - 1.11 (1.11-1.22)
      - 1.65 (1.52-2.08)
      - 7.57 (7.36-7.64)
      - 3.64 (3.36-3.69)
      - 0.47
      - 7.01
    * - two sheets of S4R in contact
      - 10.4 (10.2-10.4)
      - 13.2 (13.2-13.2)
      - 34.3 (33.6-36.8)
      - 6 (5.85-6.25)
      - 1.07
      - 0.54
    * - F-28 section, early flight
      - 42.7 (42.5-43.5)
      - 66.4 (66.3-66.4)
      - 52 (51.8-53.8)
      - 30.5 (30.1-32.3)
      - 0.94
      - 0.76
    * - two tied sheets of S4
      - 21.3 (21.2-21.4)
      - 25.8 (25.6-26.9)
      - 13.3 (12.7-13.5)
      - 8.03 (7.72-8.44)
      - 0.93
      - 0.41
    * - F-28 section, crush
      - -
      - -
      - 53.1 (52.8-54.5)
      - 32.2 (31.9-130)
      - -
      - -

.. list-table:: Median milliseconds per increment on 1, 2, 4 and 8 threads
    :header-rows: 1

    * - Case
      - Abaqus single
      - Abaqus double
      - Before
      - Now
    * - 1,000 S4R, plastic
      - 0.952 / 0.535 / 0.313 / 0.191
      - 0.919 / 0.529 / 0.312 / 0.197
      - 4.41 / 2.84 / 2.09 / 1.82
      - 1.19 / 0.685 / 0.481 / 0.316
    * - 46,656 C3D8R, elastic
      - 14.1 / 7.61 / 4.25 / 2.5
      - 23.4 / 11.9 / 6.27 / 3.52
      - 185 / 94.3 / 59.8 / 36.3
      - 21.2 / 10.4 / 5.95 / 3.44
    * - 46,656 C3D8R, plastic
      - 20 / 10.1 / 5.69 / 3.13
      - 26.7 / 14.6 / 7.52 / 4.53
      - 149 / 77.7 / 49 / 26.8
      - 25.1 / 12.9 / 7.51 / 4.04
    * - 40,000 S4R, elastic
      - 13.7 / 7.24 / 3.82 / 2.48
      - 23.2 / 12.1 / 6.3 / 4.26
      - 29.9 / 17.2 / 10.3 / 8.27
      - 19.5 / 9.61 / 5.62 / 2.91
    * - 40,000 S4R, plastic
      - 43.5 / 22.4 / 11.3 / 6.95
      - 45.4 / 23 / 11.8 / 7.16
      - 166 / 85.1 / 45.9 / 28.5
      - 49.5 / 25.2 / 13 / 7.62
    * - 40,000 S4, elastic
      - 50.4 / 25.6 / 14.1 / 7.7
      - 90.6 / 46.7 / 24 / 13.3
      - 36.4 / 20.2 / 11.8 / 8.84
      - 25.1 / 13 / 6.83 / 4.04
    * - 40,000 S4, plastic
      - 167 / 85 / 43.3 / 23.1
      - 176 / 89.6 / 45.6 / 24.7
      - 102 / 55.8 / 29.7 / 19.3
      - 90.6 / 48.3 / 24.6 / 14
    * - 10,000 S4R, 8 plies, Hashin damage
      - 7.17 / 4.12 / 2.21 / 1.26
      - 12.7 / 6.57 / 3.84 / 2
      - 16 / 10.1 / 7.25 / 5.83
      - 9.14 / 4.86 / 2.68 / 1.57
    * - 48,000 C3D4, plastic
      - 13.5 / 7.19 / 3.65 / 2.03
      - 16.3 / 8.57 / 4.42 / 2.38
      - 32.6 / 18.7 / 11.8 / 8.24
      - 21.7 / 11.2 / 6.06 / 3.31
    * - 6,000 C3D10M, plastic
      - 7.09 / 3.69 / 1.95 / 1.11
      - 9.96 / 5.19 / 2.79 / 1.65
      - 30.8 / 17.5 / 10.9 / 7.57
      - 23.5 / 12.4 / 6.56 / 3.64
    * - two sheets of S4R in contact
      - 50 / 29.3 / 15.6 / 9.46
      - 64.3 / 37.2 / 19.6 / 12.7
      - 163 / 86.6 / 47.7 / 34.3
      - 33.4 / 18 / 10.5 / 6
    * - F-28 section, early flight
      - 263 / 137 / 74.2 / 41
      - 409 / 217 / 114 / 61.8
      - 242 / 141 / 80.7 / 52
      - 165 / 97.4 / 48.9 / 30.5
    * - two tied sheets of S4
      - 95.7 / 59.5 / 32.3 / 21.3
      - 144 / 84.3 / 43.6 / 25.8
      - 63.5 / 33.6 / 19.3 / 13.3
      - 49.6 / 26.2 / 14.4 / 8.03
    * - F-28 section, crush
      - - / - / - / -
      - - / - / - / -
      - 246 / 142 / 82.2 / 53.1
      - 173 / 93.8 / 51.9 / 32.2

Three repetitions, all codes in turn within each; the tetrahedra of the last column were timed again on their own after a later change. The sheets in contact and the
F-28 section were timed again on another day, with Abaqus on 8 threads beside them (first table; its times on 1 to 4 threads are the older ones), after the loops of
:ref:`compiled-near-pairs`. crashproof then also had the contact between the free edges and the bulk viscosity of the shells, which "Before" had not; the table below compares equal models. A few of the single runs were disturbed by the other jobs (the large upper ends), so the table gives medians.

**Tetrahedra in vector loops and the closer time step**, measured later on 1 and 4 threads (four cores of the same kind of node, three repetitions, the hexahedra five; other jobs kept the load of the node at 20 to 25,
so compare within this table only). "Before" is the state of the tables above, "option" is :func:`~crashproof.explicit.step_bound.set_step_bound` (:ref:`closer-time-step`).

.. list-table:: Median milliseconds per increment on 1 / 4 threads
    :header-rows: 1

    * - Case
      - Abaqus single
      - Abaqus double
      - Before
      - Now
      - Now, option
    * - 46,656 C3D8R, elastic
      - 18.3 / 5.55
      - 27.1 / 7.81
      - 24.8 / 7.67
      - 25.1 / 7.57
      - 31.0 / 8.80
    * - 48,000 C3D4, plastic
      - 16.8 / 4.99
      - 20.0 / 5.77
      - 29.8 / 8.43
      - 12.5 / 4.50
      - 14.3 / 4.97
    * - 6,000 C3D10M, plastic
      - 8.82 / 2.61
      - 12.6 / 5.00
      - 32.7 / 11.8
      - 8.09 / 2.77
      - 11.1 / 4.07
    * - 10,000 S4R, 8 plies, Hashin damage
      - 10.2 / 3.08
      - 15.7 / 4.45
      - 13.0 / 4.32
      - 13.1 / 4.30
      - 13.2 / 4.11

.. list-table:: Increment over that of Abaqus, and time for the same model time over Abaqus single, 4 threads
    :header-rows: 1

    * - Case
      - Increment
      - Increment, option
      - Time, before
      - Time, now
      - Time, option
    * - 46,656 C3D8R, elastic
      - 0.58
      - 0.70
      - 2.38
      - 2.35
      - 2.25
    * - 48,000 C3D4, plastic
      - 0.61
      - 0.70
      - 2.78
      - 1.49
      - 1.42
    * - 6,000 C3D10M, plastic
      - 0.47
      - 0.87
      - 9.70
      - 2.27
      - 1.79
    * - 10,000 S4R, 8 plies, Hashin damage
      - 0.63
      - 0.85
      - 2.21
      - 2.20
      - 1.56

The option pays for ``C3D10M`` and the laminate. For ``C3D8R`` the bound with the hourglass control costs as much as the longer increment saves (on one thread 2.36 without and 2.41 with it), and
for ``C3D4`` little is left. The remaining difference of the increments is not in the single element: its exact frequency is used for ``C3D8R`` and ``C3D4``.

**Where Abaqus is faster, and why.** This list describes the state of the first two tables. The causes in crashproof are measured, by timers around the parts of the increment and by switching them. What Abaqus does inside is known only
from its documentation, and the reasons on its side are inferred.

- **Time step of solids.** ``C3D8R``: 0.58 of the increment of Abaqus. crashproof takes the length of Flanagan and Belytschko (1981), `V/\sqrt{2\sum|\boldsymbol b_I|^2}`,
  which is `h/\sqrt 3` for a cube; the Abaqus step is that of `h` within 1 %, with the same factor 0.9 and bulk viscosity. The bound of the element alone
  would allow 1.23 times ours for a cube at `\nu = 0.33` (`\omega^2 \le 8(\lambda \operatorname{tr}\boldsymbol G + 2\mu g_{max})/(\rho V^2)` with `\boldsymbol G = \sum \boldsymbol
  b_I\boldsymbol b_I^T` and its largest eigenvalue `g_{max}`); the rest needs a look at more than one element. We suppose that this is the global estimate of
  the Abaqus documentation. ``C3D4`` 0.61 and ``C3D10M`` 0.47 of the Abaqus increment: Cauchy-Schwarz bounds, see :doc:`solids`. On regular blocks of 1,728 ``C3D8R``, elastic and flowing, a factor of
  1.72 on the increment stayed stable (energy balance unchanged, displacements of the flowing block within 6e-5), 1.90 did not. This says nothing about distorted meshes or contact, so nothing was changed there; the bound of the element is now an option.
- **Time step of laminates.** 0.67 of Abaqus. crashproof uses the thickness-weighted `A_{11}` of the plies without their angles, as OpenRadioss does (see :doc:`composites`),
  for the quasi-isotropic layup of the test 1.5 times the wave speed of the section. A factor of 1.48 and of 1.60 stayed stable on the flat sheet (displacements within 9e-4).
- **Tetrahedra** (since then in vector loops, see above). Per increment 1.6 (``C3D4``) and 3.3 times (``C3D10M``) Abaqus. ``Tet4`` and ``Tet10M`` update one element and one point at a time. In a profile of one thread (some 20 samples
  each, before the second power of the hardening law was removed) half of ``Tet4`` was powers and more than half of ``Tet10M`` the geometry of its points. The vector loop of ``Hex8R`` shows what is possible: 5 times less for the flowing hexahedron.
- **Small models.** 0.12 ms per increment more than Abaqus with 1,000 elements: the calls from Python, 0.13 of 0.30 ms outside the element loop.
- **Precision.** The blocks of the crash solver exist in double precision only, and the default of Abaqus is single, which gives Abaqus a factor of 1.4 to 1.7 per increment for
  elastic shells and solids and for the F-28 section, 1.0 to 1.1 for flowing shells. Against its double precision crashproof needs 0.3 to 1.06 of the time per increment for all shells and hexahedra without contact, from 10,000
  elements on; in single precision Abaqus is ahead by 1.2 (``S4R`` elastic, laminate) to 1.4 (``C3D8R``).

Abaqus is not faster for fully integrated shells (``S4`` against ``Shell4FI``), flat, tied or in the F-28 section, nor for the sheets in contact: with 8 threads its default precision needs
1.4 times as much per increment as crashproof in double precision on the F-28 section, its double precision 2.2 times.

**Contacts and ties** no longer count among the causes. Milliseconds per increment before and after the loops of :ref:`compiled-near-pairs`, the same model and the same bits of the
motion:

.. list-table:: Contacts and ties on 1, 2, 4 and 8 threads
    :header-rows: 1

    * - Case
      - Before
      - After
    * - two sheets of S4R in contact, whole increment
      - 138 / 73.5 / 40.5 / 25.7
      - 33.4 / 18 / 10.5 / 6
    * - F-28 section, early flight, whole increment
      - 245 / 248 / 81.4 / 56.9
      - 165 / 97.4 / 48.9 / 30.5
    * - F-28 section, crush, whole increment
      - 241 / 138 / 81.1 / 55.4
      - 173 / 93.8 / 51.9 / 32.2
    * - TYPE25 of the crush alone
      - 46 / - / 22.4 / 23.8
      - 3.1 / - / 1.4 / 1.2
    * - contact between edges of the crush alone
      - 17.8 / - / 8.4 / 8.7
      - 1.5 / - / 0.7 / 0.7
    * - ties of the crush alone
      - 17.6 / - / 7.3 / 5.2
      - 13.8 / - / 5.2 / 3.4

The times of the crush and of the parts leave out the search; it fell into the flight on 2 threads before the change (248 ms). With a margin of 4 mm a search comes about every 205 increments in the crush and every 550 in the flight. That of TYPE25 took 1.6 s and takes
46 ms, 0.2 instead of 7.9 ms per increment of the crush; that of the edges takes 90 ms, 0.45 ms per increment, as before. Larger margins (tried up to 16 mm) save up to 0.3 ms per increment more, smaller ones cost: with 1 mm
the edges alone need 1.6 ms.

What is left on the F-28 section in flight, 30.5 ms on 8 threads and 161 ms on one: the shells 20.4 (124), the motion of the nodes and the sum of the element forces 4.3 (17), the ties
3.0 (14), most of it access to the nodes of 56,000 segments in memory, the contacts with their edges 1.3 (4), penalty ties and gravity in torch 1.1 (1.9). The shells are now two thirds.

**Reduced precision** exists only in the coupon solver (:class:`~crashproof.fused.FusedSolver`, ``precision``; ``verif/crash/cpu_abaqus/precision.py``), and on the CPU it gains
nothing. 21,952 fully integrated hexahedra, half ccf3d and half J2, 8 threads: ``fp64`` 21-24 ms per increment, ``mixed`` 29-32 ms, ``fp32`` 30-33 ms, displacements off by
6.5e-7 and 1.0e-6 of the largest after 80 increments. Until December 2026 ``fp64`` took 38-43 ms, because the polar decomposition met the slow path of ``pow``. These loops work on one element at a
time; single precision can pay only where it doubles the lanes of a vector.

**What the loops brought**, 8 threads, switched on and off in one process: nodal loops 62.1 to 48.5 ms (F-28), 1.7 to 0.21 ms (1,000 elements); ``Hex8R`` 28.7-33.8 to
3.2-3.4 ms (elastic) and 17.8-20.4 to 3.7-3.8 ms (flowing); points of ``ShellQEPH`` 21.4-23.4 to 7.3-7.4 ms. Between versions: ``Tet4`` with the corotational
update 78-97 to 7.4-8.5 ms, by a series in place of a power whose argument is next to one, the largest single factor found.
