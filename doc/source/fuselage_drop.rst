Fuselage drop test against Abaqus/Explicit
==========================================

A section of the fuselage of the Fokker F-28 falls with 9.14 m/s on a rigid ground: skin, stiffeners, frames, clips, floor beams,
struts, and heavy plates in place of the occupants. The model is 5FR_JOB1 of the public data set (doi 10.5281/zenodo.7724227, CC-BY-4.0). All runs of this page are of *our deck
of the model 5FR_JOB1*: 152,161 S4 shells, nine ties, general contact without friction, gravity, 300 ms. Two runs of
Abaqus are of the deck of the data set itself, and two of our deck with another mesh of the floor beams and other ties; they only widen the range.

In short: crush, acceleration, ground force at its peak, rebound and total plastic work agree with Abaqus within what round-off alone changes. Not within it are the
vibration that is left after the impact, more than Abaqus has, the plastic work of three of the seven parts, the ground force around 50 ms, and the energy that Abaqus creates.

.. note::

    **All runs of the whole fuselage on this page were made before the ties and the contact law of the reader were repaired** (ties without rotation pinned at the face of the main shell,
    contact stiffness and damping of Abaqus/Explicit: :ref:`the small model <small-crush>` shows how much that changes), and before the shells had bulk viscosity and drill stiffness and
    the contact had edges. Their numbers will be replaced by those of new runs. The numbers of the small model are of the present code.

    The first run of 300 ms with the repaired ties and contact law, on 8 threads of a CPU (3.8 h, 379,498 increments, from 9 ms on the energy balance is kept to 0.0015 % of the internal energy), against Abaqus/Explicit
    2021 in double precision with the same deck:

    .. list-table::
        :header-rows: 1

        * - Time, ms
          - 150
          - 200
          - 250
          - 300
        * - Kinetic energy, crashproof, J
          - 1962
          - 1045
          - 519
          - 397
        * - Kinetic energy, Abaqus, J
          - 2113
          - 1039
          - 513
          - 380
        * - Plastic work, crashproof, J
          - 49,431
          - 49,668
          - 49,746
          - 49,765
        * - Plastic work, Abaqus, J
          - 50,355
          - 50,643
          - 50,747
          - 50,791

    The plastic work is 2.0 % less than that of Abaqus. The two runs of Abaqus, in double and in single precision, differ by 0.1 % in it, so this difference is not round-off.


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
  has the work of the small membrane damping ``dn`` in it that its shells had in these runs, and no artificial energy, as :class:`~crashproof.explicit.shell4fi.Shell4FI` needs none. The table compares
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

**Two things that kept vibration alive in crashproof were found in small models.** The runs of this page were made before both were repaired. The first is the missing bulk viscosity of
shells. Abaqus gives every shell a linear bulk viscosity in the membrane and in bending, on by default (coefficient 0.06) and asked for in our deck; crashproof had none, only the damping
``dn`` of the Radioss shells, 0.001 and in the membrane only. The reader now gives the viscosity to the shells and leaves ``dn`` out (:ref:`shell-bulk-viscosity`). The bending part is a moment
`m h` with `m = b_1 (h_0^2/12)\, \rho c_d L\, \dot\kappa` [1]_: a bending mode of the angular frequency `\omega` loses its energy at a rate of about `\omega^2 b_1 L / c_d`, for the elements
of the clips (12 mm) in 8 ms at 5 kHz and in 0.2 s at 1 kHz. ``small_crush.py ring`` lets one free clip vibrate and gives the energy that is left, over the kinetic energy of the start:

.. table small_ring

.. list-table::
    :header-rows: 1
    :widths: 24 8 8 8 8 8 8 8 8 8

    * - time, ms
      - 0
      - 6.00155
      - 12.0014
      - 18.0008
      - 24.0015
      - 30.0013
      - 36.002
      - 42.0013
      - 48
    * - as the reader
      - 1.00
      - 0.33
      - 0.27
      - 0.23
      - 0.21
      - 0.19
      - 0.17
      - 0.15
      - 0.14
    * - ``bending=0.06``
      - 1.00
      - 0.93
      - 0.86
      - 0.80
      - 0.75
      - 0.70
      - 0.66
      - 0.63
      - 0.60
    * - ``viscosity=0``
      - 1.00
      - 1.02
      - 1.03
      - 1.02
      - 1.02
      - 1.02
      - 1.02
      - 1.03
      - 1.02
    * - ``viscosity=0 dn=0.001``
      - 1.00
      - 0.65
      - 0.53
      - 0.47
      - 0.45
      - 0.43
      - 0.42
      - 0.42
      - 0.41
    * - Abaqus, ``viscosity=0``
      - 1.00
      - 1.08
      - 1.08
      - 1.08
      - 1.09
      - 1.09
      - 1.08
      - 1.09
      - 1.09
    * - Abaqus, ``viscosity=0.06``
      - 1.00
      - 0.28
      - 0.24
      - 0.22
      - 0.20
      - 0.18
      - 0.17
      - 0.16
      - 0.15

.. end small_ring

With the viscosity the clip in crashproof keeps 0.14 of the energy after 48 ms, that in Abaqus 0.15; the viscosity has taken 0.86 and 0.84. Without it Abaqus loses nothing, and
neither does crashproof as the reader builds the model now. With ``dn``, as in the runs of this page, it loses its fast membrane waves and then keeps 0.41 of the energy, the plateau of
the fuselage (:ref:`the damping dn <abaqus-dn>`).

The second is the rotation about the normal of the shell (drilling). It has inertia but no stiffness in the shell of this run, so once a node spins, nothing
stops it. The free clip does not show this, as nothing makes its nodes spin; folding does. The small crush model of ``small_crush.py run`` (two columns on clips between sheets, a plate of 106 kg, contact and ties as
in the fuselage) shows both. Kinetic energy of its clips and columns in J, without the motion as a whole, one run each. At 35 ms the columns still fold (the plate stops at 40 to 47 ms), after that the model flies:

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
      - 0.904
      - 0.418
      - 0.156
      - 0.140
      - 0.079
    * - as the reader, spin about the normal
      - 0.175
      - 0.405
      - 0.311
      - 0.235
      - 0.183
    * - ``viscosity=0 drilling=0``, all other vibration
      - 1.025
      - 0.755
      - 0.829
      - 0.947
      - 1.004
    * - ``viscosity=0 drilling=0``, spin about the normal
      - 1.954
      - 1.500
      - 1.539
      - 1.458
      - 1.410
    * - ``viscosity=0``, all other vibration
      - 0.721
      - 0.606
      - 0.494
      - 0.541
      - 0.514
    * - ``viscosity=0``, spin about the normal
      - 0.099
      - 0.554
      - 0.657
      - 0.639
      - 0.626
    * - Abaqus, ``viscosity=0``, all vibration
      - 2.945
      - 2.917
      - 2.974
      - 3.037
      - 3.073
    * - Abaqus, ``viscosity=0.06``, all vibration
      - 3.173
      - 2.581
      - 1.968
      - 1.612
      - 1.300

.. end small_flight

Without viscosity the vibration of the flight does not fall, in crashproof as in Abaqus; much like the energy of the clips in the fuselage. The drill constraint more than halves the spin, but
it does not take it away: from 55 to 115 ms the spin stays at 0.55 to 0.66 J with it and at 1.4 to 1.5 J without it. The viscosity takes both: as the reader builds the model now, vibration and spin fall from 0.82 J at 55 ms to
0.26 J at 115 ms, where 2.4 J are left without viscosity and drill stiffness. In Abaqus the vibration halves in the same time with the viscosity, from 2.6 to 1.3 J. Its level is two to five times
higher there; why is not known.

Two more results of the small crush. The viscosity takes 17 to 18 J in crashproof and about 13 J in Abaqus (difference of ``ALLVD`` of the two runs; with the coefficient zero 24 J are
left, of the damping of the contact). One column alone, folded without contact, loses the same in both programs (1.70 and 1.63 J, ``verif/crash/shell_viscosity/column.py``). The contact takes 28 to 31 J in crashproof, damping included.
In Abaqus the penalties take 4 J without viscosity, and with those 24 J of damping it is 28 J.

**What the repair of ties and contact changed in this model.** Before it, the columns folded another way: the plate stopped at 23 ms, half the time of Abaqus, the contact took 68 to 72 J and the viscosity
53 to 55 J, and two seeds differed by 50 J in the plastic work of columns and clips. Now the plate stops at 47 ms (Abaqus 44.5 ms), the total plastic work is 4245 J (Abaqus 4215 J), the rebound 1.49 m/s
(1.54 m/s), and the seeds differ by 3 J. The clips take 7 % more plastic work than in Abaqus, the columns 1 % less.

What this does not show: how much of the 235 J of the fuselage belongs to each. The files of the run do not split the kinetic energy. That needs a run of the fuselage with
the viscosity and one with the drilling stiffness, or one of Abaqus with ``*BULK VISCOSITY`` 0, 0.

**Abaqus creates energy at its ties.** The sum of all energies rises by 313 J in Abaqus and by 6 J in crashproof. In small decks, ties surface to surface lose this balance in Abaqus and ties node
to surface keep it (:doc:`explicit_abaqus_decks`). The runs agree with this: with the same mesh, the energy created is 380 J with the one kind of tie and 44 J with the other.

.. _small-crush:

**The drilling rotation matters for the plastic work too.** Abaqus controls this rotation in S4; the reader gives a stiffness (``drilling = 1``) to
:class:`~crashproof.explicit.shell4.Shell4` and :class:`~crashproof.explicit.shell4.ShellQEPH`, but gave none to :class:`~crashproof.explicit.shell4fi.Shell4FI`, the shell of this run; now it does. In the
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
      - 2
      - 3383 to 3386
      - 853 to 856
      - 47.0
      - 1.49 to 1.50
      - 28 to 29
    * - ``bending=0.06``
      - 1
      - 3391
      - 856
      - 47.0
      - 1.50
      - 29
    * - ``s4=qeph``
      - 2
      - 2768 to 2799
      - 728 to 740
      - 40.5 to 41.0
      - 1.75 to 1.80
      - 27
    * - ``step=5e-7``
      - 1
      - 3385
      - 855
      - 47.0
      - 1.49
      - 28
    * - ``viscosity=0``
      - 2
      - 3393 to 3397
      - 866 to 869
      - 47.0
      - 1.41 to 1.46
      - 30 to 31
    * - ``viscosity=0 drilling=0``
      - 2
      - 3485 to 3491
      - 919 to 926
      - 40.0
      - 1.66 to 1.67
      - 39 to 40
    * - Abaqus, ``viscosity=0``
      - 1
      - 3436
      - 797
      - 43.5
      - 1.53
      - 4
    * - Abaqus, ``viscosity=0.06``
      - 1
      - 3416
      - 796
      - 44.5
      - 1.54
      - 6

.. end small_crush

The table was made before the present shear of the S4 and the present stiffness of the contact pairs (:mod:`~crashproof.explicit.increment_penalty`). The stiffness does not matter here: with four seeds each the total plastic work is 4233 to
4259 J with the former and 4242 to 4256 J with the present one (Abaqus 4215 J), the rebound 1.49 to 1.63 and 1.55 to 1.64 m/s (1.54 m/s), the stop 44 to 45 ms in both, and the energy to the contact 28 to 30 and 27 to 28 J.

With the :ref:`kinematics of S4 <shell4fi-s4>` the total does not come closer: 4253 to 4268 J with four seeds, the rebound 1.60 to 1.69 m/s. The columns take 3374 to 3389 J (Abaqus 3416 J), the clips 870 to 887 J (796 J). One column alone and
the profiles without clips agree with Abaqus within 0.2 %, so the rest of this model is not in the strains of the element. Most of it is in the ties, as the next paragraphs show.

"As the reader" is the model with viscosity and drill constraint, and with ties that interpolate at the projection of the node; the run of the fuselage on this page had neither. Without the drill constraint columns and clips take 3 and 6 % more plastic work, and the plate
stops 7 ms earlier. With :class:`~crashproof.explicit.shell4.ShellQEPH` the plastic work is 14 % less in all, 18 % less in the columns, and further from Abaqus than with
:class:`~crashproof.explicit.shell4fi.Shell4FI`. Whether these effects have the direction seen in the fuselage was not tested.

.. _small-ties:

**The ties made the clips too strong.** The deck ties *surface to surface*. Abaqus then lets each tied node follow an average of the main surface under its faces, and pins the parts together at the
reference surface of the main shell (:doc:`constraints`). Crashproof took the point below the node and the face of the main shell, which is what Abaqus does for ties *node to surface*. The model taken apart, both codes in double precision, ranges over the
seeds:

.. table small_ties

.. list-table::
    :header-rows: 1
    :widths: 24 22 8 18 18 18 14

    * - 
      - 
      - seeds
      - plastic work, clips, J
      - plastic work, columns, J
      - plastic work, all, J
      - rebound, m/s
    * - lower sheet held, no contact
      - crashproof, former ties
      - 2
      - 2686 to 2687
      - 1656
      - 4342 to 4344
      - 1.65
    * - lower sheet held, no contact
      - crashproof
      - 2
      - 2317 to 2341
      - 1902 to 1930
      - 4243 to 4247
      - 1.39 to 1.52
    * - lower sheet held, no contact
      - Abaqus
      - 2
      - 2207 to 2303
      - 1939 to 2048
      - 4242 to 4255
      - 1.35 to 1.67
    * - lower sheet held
      - crashproof, former ties
      - 2
      - 942 to 943
      - 3351 to 3353
      - 4293 to 4296
      - 1.61 to 1.64
    * - lower sheet held
      - crashproof
      - 1
      - 813
      - 3447
      - 4260
      - 1.48
    * - lower sheet held
      - Abaqus
      - 1
      - 806
      - 3433
      - 4240
      - 1.56
    * - as in the deck
      - crashproof, former ties
      - 4
      - 874 to 885
      - 3372 to 3386
      - 4254 to 4266
      - 1.56 to 1.66
    * - as in the deck
      - crashproof
      - 4
      - 817 to 826
      - 3407 to 3416
      - 4231 to 4245
      - 1.40 to 1.51
    * - as in the deck
      - Abaqus
      - 5
      - 779 to 802
      - 3405 to 3418
      - 4191 to 4212
      - 1.55 to 1.59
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

- The clips alone, all their nodes on the motion that Abaqus recorded every 0.02 ms: 785.6 J up to 40 ms, Abaqus 787.3 J. The element is not the cause.
- The first step that differs is that of the ties without any contact. With ties node to surface both codes agree, with contact too.
- The seeds move Abaqus by 22 J in the clips with these ties and by 24 J with ties node to surface. This does not cover the former difference of about 90 J.
- What remains is 3.6 % in the clips (28 J in the mean) and 0.7 % in the whole. It comes with the contact of the falling model, after 20 ms, in the webs of the upper clips; with the lower sheet held it is 0.8 % (one run each). It is not explained.
  The mass that Abaqus adds to the main nodes and tied nodes that leave the whole main surface out of the contact change nothing here. The rebound is now below that of Abaqus; with the former ties it was at the upper end or above.
- The deck has no friction. The energy to the contact, 23 J against 4 to 6 J, is a matter of booking: Abaqus has the damping of the contact, about 24 J, in ``ALLVD``.

Runs: ``small_crush.py run`` and ``deck`` with ``--set skin=held contact=none``, ``skin=held`` or ``ties=node``.


Guesses, not tested
-------------------

* *Plastic work of stiffeners (+302 J), clips (-871 J) and long beams (+798 J).* The stiffeners differ from 40 ms on, when the frames fold, the long beams and most of the clips from
  60 to 90 ms. Candidates: the drilling stiffness and the shell element (above), contact between edges, which these runs did not have, and the ties: crashproof ties
  nodes to surfaces, Abaqus surfaces to surfaces.
* *Ground force from 45 to 60 ms.* Both runs of crashproof have a peak at 48 ms (162 and 151 kN; Abaqus 128 to 138) and less at 58 ms (108 and 113 kN; Abaqus 125 to 144). It is
  the time at which the stiffeners begin to differ. The times were chosen after a look at the curves.
* *Contact thickness.* The reader cuts the thickness of the thick shells as Abaqus does, and the ground is met in the same output interval, at 4.0 ms. For contact between thin parts nothing was tested.
* *Time increment.* 0.84 microseconds in both programs, so it gives no reason for a difference between them. In the small
  crush model, as the reader builds it now, half the increment (one run) changes the plastic work of the parts and the time of the stop no more than the seeds do.
* *Contact damping.* 0.05 of the critical one in these runs, 0.03 in Abaqus and in the reader now: it goes the wrong way to explain more vibration.
* *33 J of the kinetic energy* of crashproof are in the model, but in none of its parts, constant from 100 ms on. The small model does not show this; the cause is not known.


Limits
------

* One run of crashproof to 300 ms; the one on the CPU ends at 115 ms. After that time the scatter of crashproof is not known.
* The reference is another program, not a test. Nothing here says which of the two is closer to a real fuselage.
* The runs of crashproof on this page had no contact between edges; the reader adds it now.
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
