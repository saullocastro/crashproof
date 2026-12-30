Fuselage drop test against Abaqus/Explicit
==========================================

A section of the fuselage of the Fokker F-28 falls with 9.14 m/s on a rigid ground: skin, stiffeners, frames, clips, floor beams,
struts, and heavy plates in place of the occupants. The model is 5FR_JOB1 of the public data set (doi 10.5281/zenodo.7724227, CC-BY-4.0). All runs of this page are of *our deck
of the model 5FR_JOB1*: 152,161 S4 shells, nine ties, general contact without friction, gravity, 300 ms. Two runs of
Abaqus are of the deck of the data set itself, and two of our deck with another mesh of the floor beams and other ties; they only widen the range.

In short: crush, acceleration, ground force at its peak, rebound and total plastic work agree with Abaqus within what round-off alone changes. Not within it are the
vibration that is left after the impact, more than Abaqus has, the plastic work of three of the seven parts, the ground force around 50 ms, and the energy that Abaqus creates.


How to repeat it
----------------

.. code-block:: bash

    cd verif/crash/fuselage_drop
    python run_drop.py DECK.inp OUT --shell shell4fi --device cuda     # curves.json and status.txt in OUT
    python drop_5fr.py derive --abaqus double=A.json single=B.json --run gpu=OUT/curves.json,OUT/status.txt cpu=OUT2/curves.json --twin cpu
    python drop_5fr.py page                                           # the tables of this page
    python drop_5fr.py figures ../../../doc/source/figures

``derive`` keeps the numbers of all runs in ``drop_5fr.json``; tables and figures come from this file only, and ``tests/test_fuselage_drop_page.py`` compares it with the
page. A later run gets columns of its own: ``--run gpu=... edges=...``. The decks and the outputs of Abaqus are not in the repository.


The table
---------

.. table whole

.. list-table::
    :header-rows: 1
    :widths: 28 11 11 11 13 11 11 16

    * - 
      - crashproof (gpu)
      - Abaqus, double
      - difference
      - verdict
      - round-off: Abaqus, single less double
      - round-off: crashproof, cpu less gpu
      - range of Abaqus
    * - largest crush, mm
      - 546.4
      - 547.3
      - -1.0
      - within the scatter
      - +0.3
      - +3.1
      - 536.2 to 552.7
    * - time of it, ms
      - 96
      - 95
      - +1
      - within the scatter
      - +1
      - -
      - 95 to 98
    * - largest crush, left half, mm
      - 548.0
      - 539.9
      - +8.2
      - within the scatter
      - +5.6
      - +8.3
      - 534.1 to 551.1
    * - largest crush, right half, mm
      - 544.7
      - 556.8
      - -12.0
      - open
      - -7.0
      - -2.2
      - 537.6 to 560.7
    * - largest fall of the centre of mass, mm
      - 561.1
      - 562.8
      - -1.7
      - within the scatter
      - -0.0
      - +2.7
      - 552.3 to 568.4
    * - peak acceleration of the heavy plates, g
      - 21.52
      - 22.47
      - -0.96
      - within the scatter
      - +0.30
      - -1.04
      - 21.80 to 23.25
    * - the same, left half, g
      - 22.12
      - 23.88
      - -1.76
      - **above**
      - -0.99
      - -1.34
      - 22.37 to 23.88
    * - the same, right half, g
      - 20.93
      - 21.10
      - -0.17
      - within the scatter
      - +1.78
      - -0.45
      - 21.10 to 23.38
    * - peak ground force, contact, kN
      - 273.6
      - 261.5
      - +12.1
      - within the scatter
      - +0.3
      - -20.2
      - 254.6 to 270.1
    * - peak ground force, balance of momentum, kN
      - 269.9
      - 256.2
      - +13.6
      - within the scatter
      - +0.1
      - -19.0
      - 253.7 to 272.0
    * - ground force at 48 ms, contact, kN
      - 162.3
      - 131.6
      - +30.7
      - **above**
      - -3.4
      - -11.4
      - 128.2 to 138.3
    * - ground force at 58 ms, contact, kN
      - 107.9
      - 143.1
      - -35.2
      - **above**
      - +0.6
      - +5.4
      - 124.9 to 143.7
    * - largest upward velocity of the centre of mass, m/s
      - 1.556
      - 1.607
      - -0.052
      - within the scatter
      - +0.112
      - -
      - 1.451 to 1.798
    * - rise of the centre of mass from its lowest point to the end, mm
      - 161.4
      - 180.7
      - -19.3
      - open
      - +11.2
      - -
      - 154.1 to 215.7
    * - largest internal energy, J
      - 55454
      - 55924
      - -470
      - **above**
      - +388
      - -106
      - 55797 to 56312
    * - plastic work at the end, J
      - 50780
      - 50791
      - -11
      - within the scatter
      - -62
      - +148
      - 49918 to 50791
    * - internal energy less plastic work at the end, J
      - 3431
      - 3432
      - -1
      - within the scatter
      - +146
      - -
      - 3424 to 3656
    * - kinetic energy at the end, J
      - 721
      - 380
      - +341
      - **above**
      - -88
      - -
      - 292 to 388
    * - kinetic energy, mean of the last 50 ms, J
      - 643
      - 408
      - +235
      - **above**
      - -15
      - -
      - 389 to 452
    * - kinetic energy of the centre of mass at the end, J
      - 10.9
      - 0.6
      - +10.3
      - open
      - -0.0
      - -
      - 0.5 to 12.7
    * - energy created, J
      - 6
      - 313
      - -307
      - **above**
      - +48
      - -
      - 44 to 426

.. end whole

The rules are in the notes of ``drop_5fr.py``. How to read the verdict: *within the scatter*: the difference is not larger than one that round-off makes, in Abaqus (single
against double precision) or in crashproof (the same run on a GPU and on a CPU, up to 115 ms). *Open*: larger, but inside the range of the six runs of Abaqus. *Above*: larger, and
outside this range.

**One run each is not a statistic.** The scatter is taken from two pairs of runs. If the six runs of Abaqus and the one of crashproof were seven draws of the same
distribution, crashproof would still be outside the range of the others in 2 of 7 cases. With 35 lines in both tables, some *above* are therefore expected by chance; those of the kinetic energy,
all seven parts on the same side, are not.

**What round-off does.** The runs on GPU and CPU have the same internal energy, up to 1e-7, until the skin meets the ground at 4 ms. Then the difference
grows, to 2e-3 at 10 ms, and stays below 1e-2. The peak of the ground force differs by 20 kN between the two: a difference of 12 kN to Abaqus has no meaning.

.. figure:: figures/fuselage_drop_curves.png
    :width: 100%

    Our deck in crashproof and Abaqus.

.. table parts

.. list-table::
    :header-rows: 1
    :widths: 28 11 11 11 13 11 11 16

    * - 
      - crashproof (gpu)
      - Abaqus, double
      - difference
      - verdict
      - round-off: Abaqus, single less double
      - round-off: crashproof, cpu less gpu
      - range of Abaqus
    * - plastic work, skin, J
      - 1643
      - 1742
      - -98
      - open
      - -54
      - +33
      - 1388 to 1775
    * - plastic work, stiffeners, J
      - 1061
      - 759
      - +302
      - **above**
      - -16
      - +66
      - 439 to 781
    * - plastic work, clips, J
      - 14222
      - 15093
      - -871
      - **above**
      - -99
      - -85
      - 14469 to 15093
    * - plastic work, frames, J
      - 22104
      - 22487
      - -383
      - open
      - +50
      - +110
      - 21523 to 22537
    * - plastic work, floor beams, J
      - 3402
      - 2996
      - +406
      - within the scatter
      - +65
      - -454
      - 2996 to 3780
    * - plastic work, struts, J
      - 6033
      - 6197
      - -164
      - within the scatter
      - -151
      - +195
      - 6046 to 6700
    * - plastic work, long beams, J
      - 2314
      - 1516
      - +798
      - **above**
      - +145
      - +282
      - 1516 to 1966
    * - kinetic energy, skin, J
      - 177.1
      - 128.8
      - +48.3
      - **above**
      - -17.0
      - -
      - 102.4 to 130.4
    * - kinetic energy, stiffeners, J
      - 83.6
      - 57.5
      - +26.1
      - **above**
      - -9.3
      - -
      - 42.5 to 57.8
    * - kinetic energy, clips, J
      - 66.3
      - 20.6
      - +45.7
      - **above**
      - -1.5
      - -
      - 16.5 to 24.8
    * - kinetic energy, frames, J
      - 82.3
      - 50.4
      - +32.0
      - **above**
      - -2.7
      - -
      - 43.0 to 54.1
    * - kinetic energy, floor beams, J
      - 32.9
      - 11.2
      - +21.7
      - **above**
      - +1.1
      - -
      - 10.5 to 12.4
    * - kinetic energy, struts, J
      - 8.5
      - 2.9
      - +5.6
      - **above**
      - +0.8
      - -
      - 2.9 to 6.8
    * - kinetic energy, long beams, J
      - 41.0
      - 15.0
      - +26.1
      - **above**
      - +2.0
      - -
      - 13.1 to 16.9

.. end parts

.. figure:: figures/fuselage_drop_parts.png
    :width: 100%

    The same numbers: where crashproof lies in the range of all runs of Abaqus.

The two runs of crashproof up to the end of the shorter one, 115 ms:

.. table common

.. list-table::
    :header-rows: 1
    :widths: 40 15 15 15 15

    * - 
      - crashproof (gpu)
      - crashproof (cpu)
      - Abaqus, double
      - Abaqus, single
    * - largest crush, mm
      - 546.4
      - 549.4
      - 547.3
      - 547.6
    * - largest fall of the centre of mass, mm
      - 561.1
      - 563.9
      - 562.8
      - 562.8
    * - peak acceleration of the heavy plates, g
      - 21.52
      - 20.48
      - 22.47
      - 22.77
    * - peak ground force, contact, kN
      - 273.6
      - 253.4
      - 261.5
      - 261.8
    * - largest internal energy, J
      - 55454
      - 55348
      - 55924
      - 56312
    * - plastic work at the end, J
      - 49754
      - 49902
      - 49760
      - 49830
    * - kinetic energy, mean of the last 50 ms, J
      - 4887
      - 5069
      - 5017
      - 4762
    * - energy created, J
      - 5
      - 4
      - 297
      - 316
    * - plastic work, skin, J
      - 1643
      - 1676
      - 1742
      - 1687
    * - plastic work, stiffeners, J
      - 1059
      - 1125
      - 758
      - 742
    * - plastic work, clips, J
      - 13879
      - 13794
      - 14809
      - 14703
    * - plastic work, frames, J
      - 22056
      - 22166
      - 22405
      - 22480
    * - plastic work, floor beams, J
      - 3171
      - 2718
      - 2814
      - 2899
    * - plastic work, struts, J
      - 5980
      - 6175
      - 6087
      - 5942
    * - plastic work, long beams, J
      - 1965
      - 2247
      - 1146
      - 1376
    * - kinetic energy, skin, J
      - 602.2
      - 610.9
      - 639.9
      - 573.3
    * - kinetic energy, stiffeners, J
      - 338.1
      - 341.3
      - 345.0
      - 310.8
    * - kinetic energy, clips, J
      - 75.2
      - 79.4
      - 66.6
      - 61.2
    * - kinetic energy, frames, J
      - 243.8
      - 257.5
      - 236.5
      - 219.3
    * - kinetic energy, floor beams, J
      - 85.2
      - 101.6
      - 76.6
      - 71.8
    * - kinetic energy, struts, J
      - 17.7
      - 20.3
      - 16.3
      - 16.0
    * - kinetic energy, long beams, J
      - 116.5
      - 142.2
      - 100.6
      - 93.2

.. end common


What is not the same in both codes
----------------------------------

* *Internal energy.* ``ALLIE`` of Abaqus has the artificial energy ``ALLAE`` in it (775 J at the end), and not the viscous one (1750 J). ``ALLIE`` of crashproof
  has the work of the small membrane damping ``dn`` of its shells in it, and no artificial energy, as :class:`~crashproof.explicit.shell4fi.Shell4FI` needs none. The table compares
  the total and the total less the plastic work, not the parts of it.
* *Viscous energy.* ``ALLVD`` has no counterpart in the output of crashproof. Only the sum of all energies can be compared.
* *Contact energy.* ``ALLPW`` is the work of the penalties, in crashproof with the contact damping, which Abaqus counts elsewhere. Compared only in the budget below.
* *Contact force.* In both codes the sum of the contact forces on the ground, every 0.5 ms, with the same filter; the balance of momentum of all parts gives the same peak
  within 3 %.
* *Largest plastic strain.* A value of one point, with other points in the two shells: not compared.


Findings
--------

**The kinetic energy that is left is vibration, not motion of the section.** At 300 ms the centre of mass has 11 J in crashproof and 1 J in Abaqus; the rest, 710 J against 380 J, is
vibration, in all parts. It is not put in by the impact: until 80 ms the clips have the same kinetic energy in both. Then it falls to 21 J in Abaqus, and stays
between 58 and 73 J in crashproof for 190 ms.

.. numbers of the sentences, compared with drop_5fr.json by the test

.. number 313 = values double created
.. number 6 = values gpu created
.. number 380 = values nearest created
.. number 44 = values nodes created
.. number 162 = values gpu force_48
.. number 151 = common cpu force_48
.. number 108 = values gpu force_58
.. number 113 = common cpu force_58
.. number 173 = values nodes flight_viscous
.. number 255 = values nearest flight_viscous
.. number 12 = values gpu flight_viscous

**Abaqus dissipates it, crashproof does not.** Budget from 150 to 300 ms, when the section has left the ground:

.. table flight

.. list-table::
    :header-rows: 1
    :widths: 30 10 10 10 10 10 10 10

    * - 
      - crashproof (gpu)
      - Abaqus, double
      - Abaqus, single
      - Abaqus, nearest
      - Abaqus, nodes
      - Abaqus, dataset
      - Abaqus, dataset, double
    * - work of gravity, J
      - -1067
      - -1238
      - -1343
      - -1379
      - -1563
      - -1063
      - -1041
    * - kinetic energy, J
      - -1276
      - -1733
      - -1765
      - -1620
      - -1902
      - -1344
      - -1305
    * - internal energy, J
      - +199
      - +255
      - +236
      - +1
      - +189
      - +94
      - +62
    * - viscous dissipation, less the work of the penalties of contact and ties, J
      - +12
      - +243
      - +215
      - +255
      - +173
      - +224
      - +216

.. end flight

All six runs of Abaqus lose 173 to 255 J to viscous forces, crashproof 12 J in its contact. The rest of the difference in kinetic energy is work of gravity, since the section of Abaqus rose higher.

**Two things that keep vibration alive in crashproof were found in small models.** The first is the missing bulk viscosity of shells. Abaqus gives every shell a linear bulk viscosity in the membrane and in bending, on by default (coefficient 0.06) and
asked for in our deck; crashproof has none for shells, only the damping ``dn`` of the Radioss shells, 0.001 and in the membrane only. The bending part of Abaqus is a moment
`m h` with `m = b_1 (h_0^2/12)\, \rho c_d L\, \dot\kappa` [1]_: a bending mode of the angular frequency `\omega` loses its energy at a rate of about `\omega^2 b_1 L / c_d`, for the elements
of the clips (12 mm) in 8 ms at 5 kHz and in 0.2 s at 1 kHz. ``small_crush.py ring`` lets one free clip vibrate and gives the energy that is left:

.. table small_ring

.. list-table::
    :header-rows: 1
    :widths: 24 8 8 8 8 8 8 8 8 8

    * - time, ms
      - 0
      - 6
      - 12
      - 18
      - 24
      - 30
      - 36
      - 42
      - 48
    * - as the reader
      - 1.00
      - 0.65
      - 0.53
      - 0.47
      - 0.45
      - 0.43
      - 0.42
      - 0.42
      - 0.41
    * - ``bending=0.06``
      - 1.00
      - 0.57
      - 0.41
      - 0.33
      - 0.29
      - 0.25
      - 0.23
      - 0.21
      - 0.19
    * - ``drilling=1``
      - 1.00
      - 0.70
      - 0.57
      - 0.50
      - 0.47
      - 0.44
      - 0.43
      - 0.42
      - 0.41
    * - ``viscosity=0.06``
      - 1.00
      - 0.35
      - 0.30
      - 0.26
      - 0.24
      - 0.22
      - 0.20
      - 0.19
      - 0.18

.. end small_ring

As the reader builds it, the clip loses its fast membrane waves to ``dn`` and then keeps 40 % of the energy: the plateau of the fuselage. With the viscosity of Abaqus, added for this test in
torch, it goes on losing energy, and the bending part alone does nearly as much in the end.

The second is the rotation about the normal of the shell (drilling). It has inertia but no stiffness in the shell of this run, so once a node spins, nothing
stops it. The free clip does not show this, as nothing makes its nodes spin; folding does. The small crush model of ``small_crush.py run`` (two columns on clips between sheets, a plate of 106 kg, contact and ties as
in the fuselage) shows both. Kinetic energy of its clips and columns in J, without the motion as a whole, in the flight after the impact, one run each:

.. table small_flight

.. list-table::
    :header-rows: 1
    :widths: 24 8 8 8 8 8

    * - time, ms
      - 35
      - 55
      - 75
      - 95
      - 115
    * - as the reader, all other vibration
      - 0.617
      - 0.397
      - 0.377
      - 0.324
      - 0.300
    * - as the reader, spin about the normal
      - 0.391
      - 0.398
      - 0.394
      - 0.381
      - 0.368
    * - ``drilling=1``, all other vibration
      - 0.362
      - 0.182
      - 0.178
      - 0.171
      - 0.166
    * - ``drilling=1``, spin about the normal
      - 0.019
      - 0.009
      - 0.005
      - 0.004
      - 0.003
    * - ``viscosity=0.06``, all other vibration
      - 0.175
      - 0.096
      - 0.085
      - 0.089
      - 0.068
    * - ``viscosity=0.06``, spin about the normal
      - 0.279
      - 0.269
      - 0.269
      - 0.260
      - 0.247

.. end small_flight

The spin loses 6 % in 80 ms, much like the energy of the clips in the fuselage, which does not fall at all, and is gone with ``drilling=1``. The viscosity leaves the spin and takes most of the rest.

What this does not show: how much of the 235 J of the fuselage belongs to each. The files of the run do not split the kinetic energy. That needs a run of the fuselage with
the viscosity and one with the drilling stiffness, or one of Abaqus with ``*BULK VISCOSITY`` 0, 0.

**Abaqus creates energy at its ties.** The sum of all energies rises by 313 J in Abaqus and by 6 J in crashproof. In small decks, ties surface to surface lose this balance in Abaqus and ties node
to surface keep it (:doc:`explicit_abaqus_decks`). The runs agree with this: with the same mesh, the energy created is 380 J with the one kind of tie and 44 J with the other.

**The drilling rotation matters for the plastic work too.** Abaqus controls this rotation in S4; the reader gives a stiffness (``drilling = 1``) to
:class:`~crashproof.explicit.shell4.Shell4` and :class:`~crashproof.explicit.shell4.ShellQEPH`, but none to :class:`~crashproof.explicit.shell4fi.Shell4FI`, the shell of this run. In the
small crush model it changes the plastic work of the columns by more than the seeds do (nodes moved by 1e-6 mm); so does the other shell element:

.. table small_crush

.. list-table::
    :header-rows: 1
    :widths: 24 8 18 18 16 16 16

    * - 
      - seeds
      - plastic work, columns, J
      - plastic work, clips, J
      - time of the stop, ms
      - rebound, m/s
      - energy to the contact, J
    * - as the reader
      - 3
      - 3591 to 3642
      - 601 to 653
      - 25.0 to 26.0
      - 1.43 to 1.53
      - 91 to 95
    * - ``bending=0.06``
      - 1
      - 3603
      - 631
      - 26.0
      - 1.52
      - 90
    * - ``drilling=1``
      - 2
      - 3165 to 3184
      - 641 to 658
      - 25.0 to 25.5
      - 2.06
      - 85 to 89
    * - ``s4=qeph``
      - 2
      - 3067 to 3092
      - 546 to 548
      - 20.0 to 21.0
      - 0.90 to 1.55
      - 72 to 77
    * - ``step=5e-7``
      - 1
      - 3540
      - 719
      - 29.0
      - 1.57
      - 91
    * - ``viscosity=0.06``
      - 2
      - 3521 to 3589
      - 622 to 675
      - 25.0 to 25.5
      - 1.49 to 1.57
      - 82

.. end small_crush

So the element can move plastic work between parts by 10 % and more. Whether it does so in the direction seen in the fuselage was not tested.


Guesses, not tested
-------------------

* *Plastic work of stiffeners (+302 J), clips (-871 J) and long beams (+798 J).* The stiffeners differ from 40 ms on, when the frames fold, the long beams and most of the clips from
  60 to 90 ms. Candidates: the drilling stiffness and the shell element (above), contact between edges, which crashproof does not have yet, and the ties: crashproof ties
  nodes to surfaces, Abaqus surfaces to surfaces.
* *Ground force from 45 to 60 ms.* Both runs of crashproof have a peak at 48 ms (162 and 151 kN; Abaqus 128 to 138) and less at 58 ms (108 and 113 kN; Abaqus 125 to 144). It is
  the time at which the stiffeners begin to differ. The times were chosen after a look at the curves.
* *Contact thickness.* The reader cuts the thickness of the thick shells as Abaqus does, and the ground is met in the same output interval, at 4.0 ms. For contact between thin parts nothing was tested.
* *Time increment.* 0.84 microseconds in both programs, so it gives no reason for a difference between them. The result does depend on it: in the small crush model half the increment (one run) leaves the
  total plastic work as it is, but the clips take 10 % more and the crush stops 3 ms later, more than the seeds change.
* *Contact damping.* 0.05 of the critical one here, 0.03 in Abaqus: it goes the wrong way to explain more vibration.
* *33 J of the kinetic energy* of crashproof are in the model, but in none of its parts, constant from 100 ms on. The small model does not show this; the cause is not known.


Limits
------

* One run of crashproof to 300 ms; the one on the CPU ends at 115 ms. After that time the scatter of crashproof is not known.
* The reference is another program, not a test. Nothing here says which of the two is closer to a real fuselage.
* Contact between edges is missing in crashproof. A run with it will be added.
* Cross-sections of the deformed shape would need the positions of the nodes, which the files do not have.
* The nodal means give every node the same weight; parts with uneven elements are off by a little, in all runs alike.


Times
-----

.. list-table::
    :header-rows: 1
    :widths: 46 18 18 18

    * - Run
      - Time, s
      - Increments
      - ms per increment
    * - crashproof, double precision, one of seven slices of a data-centre GPU
      - 6829
      - 357,715
      - 19.1
    * - Abaqus/Explicit 2021, double precision, 8 threads of a CPU
      - 23,682
      - 355,000
      - 66.7

These are times of two runs as they were made, not a comparison of the programs: the machines are different, and Abaqus was not run on the GPU nor with more threads. The time of crashproof has the set-up in it.
For the run of crashproof on the CPU no status file was kept, so no time is given. The energy balance of crashproof was kept to 0.010 % of the internal energy.


Reference
---------

.. [1] Dassault Systemes (2017). *Abaqus Analysis User's Guide*, Explicit Dynamic Analysis, sections on bulk viscosity and on rotational bulk viscosity for shell elements.
