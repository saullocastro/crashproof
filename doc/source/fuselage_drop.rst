Fuselage drop test against Abaqus/Explicit
==========================================

A section of the fuselage of the Fokker F-28 falls with 9.14 m/s on a rigid ground: skin, stiffeners, frames, clips, floor beams, struts, and heavy plates in place of the
occupants. The model is 5FR_JOB1 of a public data set (doi 10.5281/zenodo.7724227, CC-BY-4.0), here in *our deck* of it: 152,161 S4 shells, nine ties surface to surface, general contact
without friction, gravity, 300 ms. The reference is Abaqus/Explicit 2021 with the same deck. It is another program, not a test: nothing here says which of the two is closer to a real fuselage.

**What agrees:** crush within 1.0 %, peak acceleration, peak ground force, rebound, and the vibration that is left after the impact.

**What does not:** crashproof takes 1.8 % less plastic work, and shares it differently between the parts, most of all the floor beams (21 % less) and the long beams (21 % more). Between its first
plateau and its peak the ground force falls to 98 kN, in Abaqus to 139 kN; the largest difference of the curves is 42 kN (30 %), at 61 ms. Abaqus creates 313 J of energy and crashproof 1 J. The causes are not known, except for part of the last.


The measure: equal runs
-----------------------

The folding of thin parts amplifies rounding. The same model was therefore run twice in each program: crashproof on a GPU and on a CPU, both in double precision, Abaqus in double and in single precision.
The internal energies of the two runs of a program differ by up to 785 J in crashproof (at 69 ms) and 756 J in Abaqus (at 68 ms), and by much less at the end.

The tables compare the mean of the two runs of crashproof with the mean of the two of Abaqus. The *scatter* is the larger of the two differences between equal runs. A difference
is worth a thought where it is larger than the scatter; the last but one column gives how many times, in bold above 1. Two runs are few: if both programs were the same, this number would still be above 1 in 22 % of the lines.
So a value of 1.2 or 1.6 says little, one of 5 or more does.

The last column has two runs of Abaqus (double and single precision) with the deck of the data set itself, which differs from ours. It shows what another version of the model changes.


Motion, force and energy
------------------------

.. table whole

.. list-table::
    :header-rows: 1
    :widths: 28 17 17 16 10 12

    * - 
      - crashproof, GPU / CPU
      - Abaqus, double / single
      - difference of the means
      - difference / scatter
      - Abaqus, deck of the data set
    * - largest crush, mm
      - 550.5 / 555.1
      - 547.3 / 547.6
      - +5.3 (+1.0 %)
      - **1.2**
      - 536.2 to 536.3
    * - largest crush, left half, mm
      - 552.6 / 550.4
      - 539.9 / 545.5
      - +8.9 (+1.6 %)
      - **1.6**
      - 534.1 to 534.8
    * - largest crush, right half, mm
      - 548.5 / 560.5
      - 556.8 / 549.8
      - +1.2 (+0.2 %)
      - 0.1
      - 537.6 to 538.5
    * - peak acceleration of the heavy plates, g
      - 23.49 / 21.80
      - 22.47 / 22.77
      - +0.02 (+0.1 %)
      - 0.0
      - 23.03 to 23.25
    * - peak ground force, kN
      - 266.3 / 248.1
      - 261.5 / 261.8
      - -4.5 (-1.7 %)
      - 0.2
      - not in the file
    * - the same from the balance of momentum, kN
      - 261.5 / 250.5
      - 256.2 / 256.3
      - -0.3 (-0.1 %)
      - 0.0
      - 265.6 to 266.7
    * - ground force, top of the first plateau, kN
      - 156.5 / 160.3
      - 146.2 / 150.7
      - +10.0 (+6.7 %)
      - **2.2**
      - not in the file
    * - ground force, minimum between plateau and peak, kN
      - 99.7 / 96.6
      - 137.6 / 140.2
      - -40.8 (-29.4 %)
      - **13.3**
      - not in the file
    * - largest velocity upwards, centre of mass, m/s
      - 1.58 / 1.66
      - 1.61 / 1.72
      - -0.05 (-2.7 %)
      - 0.4
      - 1.45 to 1.48
    * - rise after the lowest point, centre of mass, mm
      - 162 / 181
      - 181 / 192
      - -15 (-7.9 %)
      - 0.7
      - 154 to 157
    * - plastic work at the end, J
      - 49830 / 49854
      - 50791 / 50729
      - -918 (-1.8 %)
      - **14.9**
      - 50760 to 50779
    * - kinetic energy, mean of the last 50 ms, J
      - 423 / 396
      - 408 / 394
      - +9 (+2.2 %)
      - 0.3
      - 389 to 394
    * - energy created, J
      - 1 / 1
      - 313 / 361
      - -336 (-99.8 %)
      - **6.9**
      - 370 to 426

.. end whole

Force and acceleration are filtered with CFC 60; the rules are in the notes of ``verif/crash/fuselage_drop/drop_5fr.py``.

.. figure:: figures/fuselage_drop_motion.png
    :width: 100%

    Crush, acceleration and ground force follow Abaqus; the ground force falls much further before the peak. Points: first plateau and minimum of each run.

**Crush and acceleration agree.** The largest crush is 5 mm larger than in Abaqus, 1.2 times the scatter. The deck of the data set gives 11 mm less than ours.

**The ground force falls too far before its peak.** Two values are compared by a rule that names no time: from the time when the filtered force first exceeds half of its peak to the peak, the two
between which it falls most, each run at its own times. The first, the top of the plateau, is 7 % higher than in Abaqus, 2.2 times the scatter. The second, the minimum, is 98 kN against 139 kN, 29 % lower and 13 times the scatter. All runs have it
within 60 to 60.5 ms. The rule was written when the curves were known.

The largest difference of the mean curves at any time is 42 kN, 30 % of the force in Abaqus, at 61 ms. The two runs of a program differ by 4 kN or less at that time, and by up to 26 kN in crashproof (at 67 ms) and 28 kN in Abaqus (at 81 ms).

Two earlier versions of crashproof (below) show the same: their minima are 92 and 108 kN. The struts also fold earlier: at 60 ms they have taken 2504 and 2727 J of plastic work in crashproof, 1543 and 1418 J in Abaqus, and 2085 and 2047 J in Abaqus
with the deck of the data set. At the end they agree. Why they start earlier is not explained.


Plastic work
------------

.. table parts

.. list-table::
    :header-rows: 1
    :widths: 28 17 17 16 10 12

    * - 
      - crashproof, GPU / CPU
      - Abaqus, double / single
      - difference of the means
      - difference / scatter
      - Abaqus, deck of the data set
    * - skin, J
      - 1703 / 1663
      - 1742 / 1688
      - -32 (-1.8 %)
      - 0.6
      - 1388 to 1395
    * - stiffeners, J
      - 724 / 642
      - 759 / 743
      - -68 (-9.0 %)
      - 0.8
      - 439 to 440
    * - clips, J
      - 14521 / 14741
      - 15093 / 14994
      - -413 (-2.7 %)
      - **1.9**
      - 14866 to 14888
    * - frames, J
      - 22182 / 22235
      - 22487 / 22537
      - -304 (-1.3 %)
      - **5.8**
      - 22017 to 22032
    * - floor beams, J
      - 2448 / 2308
      - 2996 / 3061
      - -650 (-21.5 %)
      - **4.7**
      - 3770 to 3780
    * - struts, J
      - 6232 / 6455
      - 6197 / 6046
      - +221 (+3.6 %)
      - 1.0
      - 6296 to 6331
    * - long beams, J
      - 2020 / 1810
      - 1516 / 1661
      - +326 (+20.5 %)
      - **1.6**
      - 1930 to 1966

.. end parts

.. figure:: figures/fuselage_drop_plastic.png
    :width: 100%

    The plastic work that is missing is there from 90 ms on (left); by parts, differences of both signs add up to it (right).

**The total is 918 J too low, 15 times the scatter.** Before 80 ms the difference changes its sign; at 100 ms it is 955 J and changes little after that. It belongs to the impact, not to the vibration after it.
Floor beams, clips and frames take less than in Abaqus, the long beams more. Skin, stiffeners and struts are within the scatter.

The energy balance shows where the energy is instead:

.. table budget

.. list-table::
    :header-rows: 1
    :widths: 34 12 12 12 12 14

    * - 
      - crashproof, GPU
      - crashproof, CPU
      - Abaqus, double
      - Abaqus, single
      - difference of the means
    * - in: kinetic energy at the start, J
      - 50354
      - 50354
      - 50354
      - 50354
      - 0
    * - in: work of gravity, J
      - 4770
      - 4594
      - 4519
      - 4386
      - +229
    * - in: energy created, J
      - 1
      - 1
      - 313
      - 361
      - -336
    * - out: plastic work, J
      - 49830
      - 49854
      - 50791
      - 50729
      - -918
    * - out: elastic and artificial energy, J
      - 3757
      - 3636
      - 3432
      - 3579
      - +191
    * - out: viscous forces, contact and ties, J
      - 1161
      - 1122
      - 582
      - 501
      - +600
    * - out: kinetic energy at the end, J
      - 377
      - 336
      - 380
      - 292
      - +20

.. end budget

In crashproof 600 J more go to viscous forces, contact and ties, and Abaqus has 336 J more to spend, the energy that it creates. This is bookkeeping, not a cause: a structure that folds
in another way changes all lines together.

What is known about the cause:

* It is not rounding (table), and no version of crashproof so far closes the gap. Two earlier versions of crashproof took 49765 J (commit 32ade45, ties as node to surface) and 49492 J (c33d94d, new shell and contact stiffness), the present one with
  the averaging ties of Abaqus 49830 and 49854 J. The floor beams took 2507 and 3122 J in them: they depend on the model far more than the two equal runs show.
* The kind of tie matters in Abaqus. On another mesh of the floor beams it takes 50520 J with ties surface to surface and 49918 J with ties node to surface, one run each. The second kind creates
  little energy (below), and its plastic work is near that of crashproof. This is a hint, not a proof.
* The small model below has more plastic work in its clips than Abaqus, not less. It does not explain the fuselage.


Vibration after the impact
--------------------------

**It agrees with Abaqus.** From 150 ms on the section is in the air. The kinetic energy of the last 50 ms is 423 and 396 J in crashproof, 408 and 394 J in Abaqus, and in each part the difference is within the scatter.
Only 22 to 60 J of it are motion of the centre of mass. From 150 to 300 ms viscous forces, contact and ties take 250 and 222 J in crashproof, 243 and 215 J in Abaqus.

.. figure:: figures/fuselage_drop_vibration.png
    :width: 100%

    The kinetic energy falls as in Abaqus; without bulk viscosity Abaqus keeps more.

The bulk viscosity of the shells (:ref:`shell-bulk-viscosity`) matters here: Abaqus without it keeps 659 J. That run also creates 1094 J, most of it in the air, and has 1686 J of plastic work after 150 ms where
the normal run has 436 J.


Energy that Abaqus creates
--------------------------

The sum of all energies rises by 313 and 361 J in Abaqus, by less than 1 J in crashproof. In small decks Abaqus loses this balance at ties surface to surface and keeps it at ties node to surface
(:doc:`explicit_abaqus_decks`). The fuselage agrees with this: on the other mesh of the floor beams it creates 380 J with the first kind and 44 J with the second. So most of it comes from the ties; the rest is not explained.

.. _small-crush:

.. _small-ties:

A small crush model
-------------------

A plate of 106 kg falls on two columns, which hang on thin clips tied to two sheets: sections, contact and ties are those of the fuselage. A run takes minutes, so most were repeated with nodes
moved by 1e-6 mm (``verif/crash/fuselage_drop/small_crush.py``). Both programs in double precision:

.. table small_ties

.. list-table::
    :header-rows: 1
    :widths: 26 14 8 16 18 18 14

    * - 
      - 
      - runs
      - plastic work, clips, J
      - plastic work, columns, J
      - plastic work, all, J
      - rebound, m/s
    * - ties as in the deck
      - crashproof
      - 4
      - 817 to 826
      - 3407 to 3416
      - 4231 to 4245
      - 1.40 to 1.51
    * - ties as in the deck
      - Abaqus
      - 5
      - 779 to 802
      - 3405 to 3418
      - 4191 to 4212
      - 1.55 to 1.59
    * - the same, lower sheet held
      - crashproof
      - 1
      - 813
      - 3447
      - 4260
      - 1.48
    * - the same, lower sheet held
      - Abaqus
      - 1
      - 806
      - 3433
      - 4240
      - 1.56
    * - ties node to surface
      - crashproof
      - 4
      - 874 to 892
      - 3380 to 3390
      - 4255 to 4272
      - 1.55 to 1.66
    * - ties node to surface
      - Abaqus
      - 4
      - 866 to 890
      - 3378 to 3389
      - 4244 to 4270
      - 1.57 to 1.64

.. end small_ties

With ties node to surface all ranges overlap. With ties surface to surface, as in the deck, the clips take 3.6 % more plastic work than in Abaqus and the whole 0.7 % more, and the rebound is slower. With the
lower sheet held, so without the contact on the ground, the clips differ by 0.8 % only (one run each). This points to that contact; the cause is not known.


Times
-----

.. table cost

.. list-table::
    :header-rows: 1
    :widths: 40 40 20

    * - 
      - processor
      - time, s
    * - crashproof, GPU, double precision
      - one slice (1g.10gb) of an A100 GPU
      - 10107
    * - crashproof, CPU, double precision
      - 8 threads
      - 13683
    * - Abaqus, double precision
      - 8 threads
      - 23682
    * - Abaqus, single precision
      - 8 threads
      - 15283

.. end cost

Times of the whole drop from start to end, one run each. **The machines were shared with other jobs**, so they are no benchmark; the GPU was one of up to seven slices of a card.


How to repeat it
----------------

.. code-block:: bash

    cd verif/crash/fuselage_drop
    python run_drop.py DECK.inp OUT --shell shell4fi --device cuda     # curves.json and status.txt in OUT
    python drop_5fr.py derive --abaqus double=A.json single=B.json --run gpu=OUT/curves.json,OUT/status.txt cpu=OUT2/curves.json,OUT2/status.txt --twin cpu
    python drop_5fr.py page                                            # the tables of this page
    python drop_5fr.py figures

``derive`` writes ``drop_5fr.json``; tables and figures come from it, and ``tests/test_fuselage_drop_page.py`` compares every number of this page with it. The runs of crashproof are of commit 9ef6377.
The decks and the outputs of Abaqus are not in the repository.

.. The numbers of the sentences, compared with the json files by the test: "number SHOWN = TABLE RUN KEY" (of summary the absolute value), "constant SHOWN" for those of the model,
   "within" and "above" for what the sentences call within or above the scatter.

.. number 1.0 = summary percent crush
.. number 1.8 = summary percent plastic
.. number 21 = summary percent plastic_floor_beams
.. number 21 = summary percent plastic_long_beams
.. number 7 = summary percent force_first
.. number 2.2 = summary ratio force_first
.. number 98 = summary crashproof force_low
.. number 139 = summary abaqus force_low
.. number 29 = summary percent force_low
.. number 13 = summary ratio force_low
.. number 60 = values double force_low_ms
.. number 60 = values single force_low_ms
.. number 60.5 = values gpu force_low_ms
.. number 60.5 = values cpu force_low_ms
.. number 42 = summary force_apart difference
.. number 30 = summary force_apart percent
.. number 61 = summary force_apart ms
.. number 4 = summary force_apart abaqus_then
.. number 26 = summary force_apart crashproof
.. number 67 = summary force_apart crashproof_ms
.. number 28 = summary force_apart abaqus
.. number 81 = summary force_apart abaqus_ms
.. number 92 = values pinned force_low
.. number 108 = values stiffness force_low
.. number 313 = values double created
.. number 361 = values single created
.. number 1 = values gpu created
.. number 1 = values cpu created
.. number 785 = summary apart crashproof
.. number 69 = summary apart crashproof_ms
.. number 756 = summary apart abaqus
.. number 68 = summary apart abaqus_ms
.. number 22 = summary rule chance
.. number 1.2 = summary ratio crush
.. number 1.6 = summary ratio crush_left
.. number 1.6 = summary ratio plastic_long_beams
.. number 5 = summary difference crush
.. number 11 = summary data_set crush
.. number 2504 = values gpu plastic_struts_60
.. number 2727 = values cpu plastic_struts_60
.. number 1543 = values double plastic_struts_60
.. number 1418 = values single plastic_struts_60
.. number 2085 = values dataset_double plastic_struts_60
.. number 2047 = values dataset plastic_struts_60
.. number 918 = summary difference plastic
.. number 15 = summary ratio plastic
.. number 955 = summary difference plastic_100
.. number 600 = summary difference viscous
.. number 336 = summary difference created
.. number 49765 = values pinned plastic
.. number 49492 = values stiffness plastic
.. number 49830 = values gpu plastic
.. number 49854 = values cpu plastic
.. number 2507 = values pinned plastic_floor_beams
.. number 3122 = values stiffness plastic_floor_beams
.. number 50520 = values nearest plastic
.. number 49918 = values nodes plastic
.. number 380 = values nearest created
.. number 44 = values nodes created
.. number 423 = values gpu kinetic_mean
.. number 396 = values cpu kinetic_mean
.. number 408 = values double kinetic_mean
.. number 394 = values single kinetic_mean
.. number 22 = values gpu kinetic_mass_mean
.. number 60 = values single kinetic_mass_mean
.. number 250 = values gpu viscous_flight
.. number 222 = values cpu viscous_flight
.. number 243 = values double viscous_flight
.. number 215 = values single viscous_flight
.. number 659 = values no_viscosity kinetic_mean
.. number 1094 = values no_viscosity created
.. number 1686 = values no_viscosity plastic_flight
.. number 436 = values double plastic_flight
.. number 3.6 = small deck plastic_clips
.. number 0.7 = small deck plastic
.. number 0.8 = small held plastic_clips
.. constant 9.14 152,161 300 2021 60 50 80 90 100 150 106 1e-6
.. within crush_right fall acc force force_balance rebound rise kinetic_mean viscous_flight plastic_skin plastic_stiffeners plastic_struts kinetic_skin kinetic_stiffeners kinetic_clips kinetic_frames kinetic_floor_beams kinetic_struts kinetic_long_beams
.. above force_first force_low plastic plastic_100 plastic_floor_beams plastic_clips plastic_frames plastic_long_beams plastic_struts_60 created viscous
