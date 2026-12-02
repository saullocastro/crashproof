Verification
============

The solver was verified against Abaqus/Explicit on a ladder of problems of
growing size, each adding one ingredient to the previous ones: the material
point, single elements, a block of two materials, a notched strip with
damage, and the full coupons. The Abaqus models are the reference decks,
read unchanged by :func:`.model_from_deck`; the solver uses its own stable
increment, so the number of increments differs from Abaqus. The scripts are
in ``verif/``; their outputs are kept with the project that uses the solver.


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
    * - torch, :mod:`fextorch.materials.ccf3d`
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


Full coupons
------------

Three compression coupons of the reference set, unnotched (UNC), open-hole
(OHC) and notched (NC), 44,160 to 47,200 elements, with the fused CUDA
solver on one A100 80GB and the element mass-scaling factors of Abaqus. The
force histories were compared as functions of the grip shortening, with the
history of the solver interpolated on the time grid of Abaqus. Quantities:
`F_1`, `u_1`, force and shortening at the first load drop of 5 %; `F_{max}`
the peak force; the plateau force after the peak; `K` the
secant stiffness of the initial branch; `\Delta F_{rms}` the root mean square of the difference of
the force histories, relative to the peak force; the Jaccard index of the
elements with damage above 0.5 at the end.

.. list-table:: Open-hole and notched coupons against Abaqus/Explicit
    :header-rows: 1

    * - Quantity
      - OHC Abaqus
      - OHC solver
      - OHC diff.
      - NC Abaqus
      - NC solver
      - NC diff.
    * - `F_1` (N)
      - 691.46
      - 689.03
      - -0.35 %
      - 877.09
      - 809.68
      - -7.7 %
    * - `u_1` (mm)
      - 0.09729
      - 0.09729
      - 0.0 %
      - 0.2064
      - 0.1025
      - -50 %
    * - `F_{max}` (N)
      - 885.48
      - 881.03
      - -0.50 %
      - 877.09
      - 879.70
      - +0.30 %
    * - plateau (N)
      - 861.07
      - 856.44
      - -0.54 %
      - 739.39
      - 752.06
      - +1.71 %
    * - `K` (N/mm)
      - 7723.4
      - 7722.8
      - -0.01 %
      - 9237.3
      - 9236.5
      - -0.01 %
    * - `\Delta F_{rms}` / `F_{max}`
      -
      -
      - 1.2 %
      -
      -
      - 3.1 %
    * - Jaccard `d_1`, `d_2`, `d_6`
      -
      -
      - 0.93, 0.96, 0.99
      -
      -
      - 0.83, 0.82, 0.88
    * - ``ALLWK`` (mJ)
      - 783.70
      - 781.83
      - -0.24 %
      - 731.09
      - 721.74
      - -1.3 %
    * - ``ALLPD`` (mJ)
      - 631.40
      - 648.61
      - +2.7 %
      - 616.03
      - 5340.8
      - see below
    * - increments, `\Delta t`
      -
      - 367,053, 2.27e-8 s
      -
      -
      - 366,433, 2.27e-8 s
      -
    * - mass change
      -
      - +304.0 %
      -
      -
      - +349.6 %
      -

On the open-hole coupon the solver reproduces Abaqus/Explicit through the
whole analysis: peak and plateau within 0.6 %, the damage maps nearly
identical. On the notched coupon the peak, plateau and stiffness agree within
2 %; the 7.7 % in `F_1` is not a difference of the response but of the
criterion, which picks an earlier, small load drop in the solver's history
(`u_1` halves).

The ``ALLPD`` of the notched coupon exceeds its ``ALLWK``, which violates
the energy balance :eq:`en-balance`: this energy result is not valid. It is
the same symptom as that of the inverted nylon points of
:doc:`element_deletion`, and the coupon runs were made before the deletion
of inverted elements was added; the notched coupon has to be run again with
it before its energies are used. Its forces and damage maps agree with
Abaqus as shown.

The unnotched coupon was run before the same rule, and its state became
non-finite at `t = 7.25 \times 10^{-3}` s of 8.33e-3 s, after about twenty
nylon points inverted, see :doc:`element_deletion`. Up to the peak it agrees
with Abaqus: `F_{max}` +0.17 %, shortening at the peak +0.45 %, `F_1` +0.98 %.
After the peak, the two analyses follow different paths of a chaotic snap
(at a shortening of 0.25 mm, 1163 N against 344 N), and the plateau differs
by +4.6 %; its damage maps at the end are not comparable.

All quantities are in the units of the decks (N, mm, mJ = N mm).
