Verification
============

The solver was verified against Abaqus/Explicit on a ladder of problems of
growing size, each adding one ingredient to the previous ones: the material
point, single elements, a block of two materials, a notched strip with
damage, and the full coupons. The Abaqus models are the reference decks,
read unchanged by :func:`.model_from_deck`; the solver uses its own stable
increment, so the number of increments differs from Abaqus. The scripts are
in ``verif/``; their outputs are kept with the project that uses the solver.

In the tables below, ``ALLPD`` is the total dissipation of the materials, as
the Abaqus ``ALLPD`` of a VUMAT deck. Since 2026-12-23 the solver splits it
into ``ALLPD`` (nylon) and ``ALLDMD`` (``ccf3d``), see :doc:`energies`; the
compared value is their sum (``tests/test_single_element_abaqus.py``).


Material point
--------------

The two ports of ``ccf3d`` were compared with the gfortran build of the
Fortran user material on the 28 recorded strain paths of the verification
of the user material (``verif/ccf3d_port_check.py``,
``verif/ccf3d_cuh_check.py``, ``tests/test_ccf3d.py``,
``tests/test_ccf3d_cuh.py``):

.. list-table::
    :header-rows: 1

    * - Port
      - Stress
      - State variables 1-24
    * - torch, :mod:`crashproof.materials.ccf3d`
      - `\le` 5.3e-16
      - `\le` 1e-12, except the output-only variables 13-17 where a stress
        component is round-off noise
    * - C++, ``csrc/ccf3d.cuh`` (host)
      - bit-identical
      - bit-identical

The vectorised call gives the same result as the point-by-point one.


Single elements
---------------

One C3D8 element with all nodes prescribed, run with Abaqus/Explicit and the
solver with the same number of increments (``verif/run_se.py``; decks and
Abaqus histories of two of them in ``tests/data``):

.. list-table::
    :header-rows: 1

    * - Case
      - Quantity
      - Relative difference
    * - ``ccf3d``, simple shear to `\gamma = 0.3`, damaged to `d_6 = 0.999`
      - end force; stress in the material frame; integrated strain
        (SDV 25-30); force history
      - 2e-5; 2e-5; 5e-5; `\le` 0.1 %, except 3 % at the snap of the damage
    * - nylon (J2), simple shear to `\gamma = 1`, Jaumann frame
      - shear force; normal force
      - 2e-4; 5 % (22 % with the Green-Naghdi frame)
    * - orthotropic at 30 degrees, simple shear to `\gamma = 0.5`
      - force
      - 0.85 % (Abaqus lies between the incremental and a total
        logarithmic-strain form; not used in the coupons)
    * - ``ccf3d`` in bending, deletion
      - time of deletion
      - 5.20e-5 s against 5.21e-5 s with ``del_mode='any'``

The last case fixed the rule of :doc:`element_deletion`, and the nylon case
the frame of the nylon, :doc:`kinematics_frames`.


Block of two materials
----------------------

A block of 256 C3D8 elements with the J2 nylon and orthotropic layers at 0
and 30 degrees, loaded through yield:

* mass change by fixed mass scaling +658.83 %, the same as Abaqus;
* force within 0.14 % of Abaqus/Explicit through yield (0.137 % with the
  Jaumann frame for the nylon, 0.133 % with Green-Naghdi);
* ``ALLIE`` within 1e-5, ``ALLPD`` +0.8 %.


Notched strip
-------------

A notched strip of 4608 C3D8 elements with ``ccf3d`` and nylon, loaded past
the peak, without element deletion (as in its deck), run with the torch
solver on the CPU in 52,188 increments (Abaqus/Explicit: 45,627), with the
element mass-scaling factors exported from Abaqus (mass change +419.408 %,
Abaqus 419.4 %):

.. list-table::
    :header-rows: 1

    * - Quantity
      - Abaqus/Explicit
      - Solver
      - Difference
    * - peak force
      - 381.0 N
      - 383.0 N
      - +0.53 %
    * - displacement at the peak
      -
      -
      - +2.2 %
    * - displacement at the first 5 % load drop
      -
      -
      - +2.9 %
    * - secant stiffness
      -
      -
      - -0.01 %
    * - end force
      - 199.7 N
      - 195.8 N
      - -2.0 %
    * - ``ALLWK``; ``ALLPD``
      -
      -
      - +0.9 %; +9.8 %

The force-displacement curves agree within 0.3 % up to the peak. After the
snap at the peak both show the ringing of an explicit analysis, at 254-270 N
against 259-261 N, then 196-224 N against 191-205 N. The damaged elements
(damage variable above 0.5) were compared with the Jaccard index, the size
of the intersection of the two sets over the size of their union, over the
frames with damage: 0.84-0.93 for `d_1`, 0.83-0.91 for `d_6` and 0.41-0.51
for `d_2`, with more matrix damage in the solver (133 elements against 107
at the end). The matrix damage `d_2` was found earlier to depend on the
number of increments, which differs between the two runs.

The same strip run with the fused increment on the CPU and the GPU
reproduces the torch run through the peak (`F_{max}` +0.53 %, secant
stiffness -0.01 % against Abaqus). A first set of fused runs left the torch
path after the peak (end force 132-140 N), on the CPU and the GPU, with or
without fused multiply-add, so the difference was not rounding. Running the
fused state through the torch increment one step at a time located it at
the first element deleted by the fused increment alone: that increment
deleted ``ccf3d`` points whenever their deletion variable reached 0, also
when the deck names no deletion variable, as here (``*Depvar`` without
``delete=``); the torch increment and Abaqus delete only through the
variable named in the deck. With the fused increment corrected:

.. list-table::
    :header-rows: 1

    * - Quantity
      - Abaqus/Explicit
      - torch increment
      - fused increment
    * - elements deleted
      - 0
      - 0
      - 0
    * - mean force for `u > 0.11` mm
      - 189.3 N
      - 189.6 N
      - 189.0 N
    * - ``ALLPD`` (mJ)
      - 14.62
      - 16.05
      - 16.04
    * - force at the last increment
      - 199.7 N
      - 195.8 N
      - 186.3 N

The last-increment forces differ by the post-peak ringing, which spans
164-215 N; the mean force after the peak agrees within 0.2 %. The torch and
C++ ports of ``ccf3d`` agree to round-off through the damage. The coupon
decks below name their deletion variable (``delete=31``), so their results
were not affected.


Full coupons
------------

Three compression coupons of the reference set, unnotched (UNC), open-hole
(OHC) and notched (NC), 44,160 to 47,200 elements, with the fused CUDA
solver on one A100 80GB, the element mass-scaling factors of Abaqus and the
deletion of elements with an inverted point (:doc:`element_deletion`). The
force histories were compared as functions of the grip shortening, with the
history of the solver interpolated on the time grid of Abaqus. Quantities:
`F_1`, `u_1`, force and shortening at the first load drop of 5 %; `F_{max}`
the peak force; the plateau force after the peak; `K` the secant stiffness
of the initial branch; `\Delta F_{rms}` the root mean square of the
difference of the force histories, relative to the peak force; the Jaccard
index of the elements with damage above 0.5 at the end.

.. list-table:: Coupons against Abaqus/Explicit (difference of the solver)
    :header-rows: 1

    * - Quantity
      - OHC Abaqus
      - OHC diff.
      - NC Abaqus
      - NC diff.
      - UNC Abaqus
      - UNC diff.
    * - `F_1` (N)
      - 691.46
      - -0.35 %
      - 877.09
      - -7.7 %
      - 2999.9
      - +0.98 %
    * - `u_1` (mm)
      - 0.09729
      - 0.0 %
      - 0.2064
      - -50 %
      - 0.1364
      - +1.8 %
    * - `F_{max}` (N)
      - 885.48
      - -0.50 %
      - 877.09
      - +0.30 %
      - 2999.9
      - +0.98 %
    * - plateau (N)
      - 861.07
      - -0.54 %
      - 739.39
      - +1.71 %
      - 1047.1
      - +4.6 %
    * - `K` (N/mm)
      - 7723.4
      - -0.01 %
      - 9237.3
      - -0.01 %
      - 22,447.5
      - -0.03 %
    * - `\Delta F_{rms}` / `F_{max}`
      -
      - 1.2 %
      -
      - 1.7 %
      -
      - 3.0 %
    * - Jaccard `d_1`, `d_2`, `d_6`
      -
      - 0.93, 0.96, 0.99
      -
      - 0.86, 0.86, 0.92
      -
      - 0.62, 0.64, 0.62
    * - ``ALLWK`` (mJ)
      - 783.70
      - -0.24 %
      - 731.09
      - -0.72 %
      - 1053.9
      - +2.5 %
    * - ``ALLPD`` (mJ)
      - 631.40
      - +2.7 %
      - 616.03
      - +9.0 %
      - 858.16
      - +13 %
    * - increments of the solver
      -
      - 367,053
      -
      - 366,433
      -
      - 203,662
    * - mass change
      -
      - +304.0 %
      -
      - +349.6 %
      -
      - +319.1 %

On the open-hole coupon the solver reproduces Abaqus/Explicit through the
whole analysis: peak and plateau within 0.6 %, the damage maps nearly
identical. No element inverted, so the deletion of inverted elements never
acted and the run is identical to the one made before that rule existed.

On the notched coupon the peak, plateau and stiffness agree within 2 %. The
7.7 % in `F_1` is a difference of the criterion, not of the response: at a
shortening of 0.10-0.12 mm both curves have a local load drop at the notch,
from 797 to 797 N in Abaqus and from 803 to 764 N (-4.9 %) in the solver,
which only the solver's history pushes past the 5 % threshold. A first run
of this coupon, made before inverted elements were deleted, had nylon points
that inverted without the state becoming non-finite: its ``ALLPD`` of
5,341 mJ exceeded its ``ALLWK``, against the energy balance
:eq:`en-balance`. With the rule, ``ALLPD`` is 671 mJ against Abaqus 616 mJ,
the force histories agree better (`\Delta F_{rms}` 1.7 % instead of
3.1 %), and the energies are valid.

On the unnotched coupon, without the rule, about twenty nylon points
inverted in the crush zone and the state became non-finite at
`t = 7.25 \times 10^{-3}` s of 8.33e-3 s. With the rule, 16 nylon elements
are deleted and the analysis runs to the end. Up to the peak it agrees with
Abaqus (`F_{max}` +1.0 %, `K` -0.03 %), and the force at the end is within
0.4 %; after the peak the two analyses follow different paths of a snap
that is sensitive to small differences, as explicit post-peak paths are,
so the plateau (+4.6 %), the dissipated energy and the damage maps differ
more.

All quantities are in the units of the decks (N, mm, mJ = N mm).
