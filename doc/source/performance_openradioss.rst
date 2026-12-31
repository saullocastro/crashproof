.. _performance-openradioss:

CPU against OpenRadioss
=======================

Time per increment of crashproof and of OpenRadioss (released program latest-20260615, used as a black box) for the same meshes, materials, start velocities and loads as
in the comparison with Abaqus/Explicit (:ref:`performance-cpu-abaqus`). ``verif/crash/cpu_openradioss/rad_decks.py`` writes the Radioss decks and ``bench.py`` runs both codes in turn
on the same cores of one node (two Xeon Gold 5218), one run at a time, one hardware thread per core of one socket. crashproof reads the same deck
(:doc:`explicit_radioss_decks`), except for the fully integrated shells: its reader refuses ``Ishell = 12``, and it takes the S4 of the Abaqus deck of that mesh.

Both codes are timed over the same model time, a third to nine tenths of the run, without start and output. The time step factor is 0.9, the default of both. crashproof
computes in double precision only; OpenRadioss has programs for both. With two runs each on plastic shells, plastic hexahedra and contact, eight MPI ranks and mixtures
of ranks and threads were at best 7 % faster than eight OpenMP threads (shells) and at worst twice as slow (two ranks with four threads, hexahedra), so OpenRadioss runs with OpenMP threads. The threads of both codes are bound to cores. Other jobs ran on the other cores (load of the node 4-23, median 10), and when one of them came to a core of ours that run was slower,
so read the medians; a range above 10 % is marked.

What is compared with what: ``Ishell = 24`` with :class:`~crashproof.explicit.shell4.ShellQEPH`; ``Ishell = 12`` with :class:`~crashproof.explicit.shell4fi.Shell4FI`, two different elements with 2 x 2 points;
``Isolid`` 24 and 1 with the two hourglass controls of :meth:`Hex8R.radioss <crashproof.explicit.hex8r.Hex8R.radioss>`; ``/TETRA4`` with :class:`~crashproof.explicit.tetpenta.Tet4`; the quadratic ``/TETRA10`` with the composite
:class:`~crashproof.explicit.tetpenta.Tet10M`, again two different elements; law 25 with :class:`~crashproof.explicit.composite.TsaiWuCompSh`; ``TYPE7``, ``TYPE25`` and ``TYPE2`` with the interfaces of the same names. Shells have five
points and follow the strain in thickness (``Iplas = 1``, ``Ithick = 1``).

.. table speed8

.. list-table:: Milliseconds per increment on 8 processors, median (smallest-largest)
    :header-rows: 1

    * - Case
      - OpenRadioss single
      - OpenRadioss double
      - crashproof (double)
      - Nanoseconds per element and increment, OpenRadioss double / crashproof
      - Increment, crashproof over OpenRadioss
      - Time for the same model time, crashproof over OpenRadioss single / double
    * - 40,000 shells, elastic
      - 2.44 (2.31-4.27) [#s]_
      - 3.25 (3.16-3.58) [#s]_
      - 3.72 (3.56-3.9)
      - 81 / 93
      - 1.00
      - 1.53 / 1.15
    * - 40,000 shells, plastic
      - 7.27 (7.22-8.11) [#s]_
      - 12.4 (12.2-13.2)
      - 9.12 (8.59-9.87) [#s]_
      - 311 / 228
      - 1.00
      - 1.25 / 0.73
    * - 40,000 shells, fully integrated, elastic
      - 10 (10-10.9)
      - 11.8 (11.6-20.7) [#s]_
      - 4.45 (4.33-5.11) [#s]_
      - 296 / 111
      - 0.94
      - 0.47 / 0.40
    * - 40,000 shells, fully integrated, plastic
      - 28.6 (28-30.8)
      - 48.7 (47.8-87.8) [#s]_
      - 14.6 (13.7-16) [#s]_
      - 1218 / 364
      - 0.94
      - 0.54 / 0.32
    * - 46,656 hexahedra, elastic
      - 4.28 (4.12-4.56) [#s]_
      - 6.22 (6.03-6.62)
      - 9.59 (9.51-10.4)
      - 133 / 206
      - 1.00
      - 2.24 / 1.54
    * - 46,656 hexahedra, plastic
      - 5.36 (5.12-6) [#s]_
      - 8.09 (7.84-8.72) [#s]_
      - 13.4 (11.8-31.6) [#s]_
      - 173 / 287
      - 1.00
      - 2.50 / 1.65
    * - 46,656 hexahedra, plastic, viscous hourglass
      - 3.98 (3.84-5.53) [#s]_
      - 6.28 (6.06-6.81) [#s]_
      - 10.9 (9.73-24.1) [#s]_
      - 135 / 233
      - 1.00
      - 2.73 / 1.73
    * - 48,000 tetrahedra, plastic
      - 2.46 (2.3-2.93) [#s]_
      - 4.05 (3.93-4.75) [#s]_
      - 1.71 (1.62-2.61) [#s]_
      - 84 / 36
      - 0.58
      - 1.20 / 0.72
    * - 6,000 tetrahedra of 10 nodes, plastic
      - 1.81 (1.8-2.33) [#s]_
      - 2.49 (2.39-5.06) [#s]_
      - 1.23 (1.11-1.93) [#s]_
      - 415 / 204
      - 0.70
      - 0.96 / 0.70
    * - 10,000 shells, 8 plies
      - 2.81 (2.5-3.82) [#s]_
      - 3.96 (3.61-12.3) [#s]_
      - 1.81 (1.66-2.44) [#s]_
      - 396 / 181
      - 1.00
      - 0.64 / 0.46
    * - 40,000 shells, contact TYPE7
      - 7.16 (6.94-8.34) [#s]_
      - 9.94 (9.32-12.2) [#s]_
      - 12.6 (11.7-13)
      - 248 / 315
      - 1.00
      - 1.74 / 1.26
    * - 40,000 shells, contact TYPE25
      - 11.8 (11-13.8) [#s]_
      - 14.5 (13.9-16.5) [#s]_
      - 11.2 (10.3-30.9) [#s]_
      - 362 / 280
      - 1.15
      - 0.78 / 0.67
    * - two tied sheets, 40,000 shells
      - 7.43 (6.64-7.64) [#s]_
      - 10.4 (9.8-11.5) [#s]_
      - 8.66 (7.93-9.47) [#s]_
      - 261 / 216
      - 1.00
      - 1.17 / 0.83

.. end speed8

.. table speed1

.. list-table:: Milliseconds per increment on one processor, median (smallest-largest)
    :header-rows: 1

    * - Case
      - OpenRadioss single
      - OpenRadioss double
      - crashproof (double)
      - Nanoseconds per element and increment, OpenRadioss double / crashproof
      - Increment, crashproof over OpenRadioss
      - Time for the same model time, crashproof over OpenRadioss single / double
    * - 40,000 shells, elastic
      - 13.8 (12.2-14) [#s]_
      - 19.7 (19.1-20.1)
      - 23 (22.8-26) [#s]_
      - 492 / 576
      - 1.00
      - 1.67 / 1.17
    * - 40,000 shells, plastic
      - 50 (49.6-50.5)
      - 88.8 (88.4-88.8)
      - 62 (60.7-62.1)
      - 2220 / 1549
      - 1.00
      - 1.24 / 0.70
    * - 40,000 shells, fully integrated, elastic
      - 73.5 (67.5-76.3) [#s]_
      - 85.9 (82.9-87.5)
      - 27 (25.2-27.5)
      - 2148 / 675
      - 0.94
      - 0.39 / 0.33
    * - 40,000 shells, fully integrated, plastic
      - 208 (202-211)
      - 351 (346-394) [#s]_
      - 97.9 (96.6-109) [#s]_
      - 8771 / 2449
      - 0.94
      - 0.50 / 0.30
    * - 46,656 hexahedra, elastic
      - 28.3 (27.8-28.4)
      - 41.9 (41-42.6)
      - 63 (62.6-71.8) [#s]_
      - 898 / 1351
      - 1.00
      - 2.23 / 1.50
    * - 46,656 hexahedra, plastic
      - 34.3 (33.4-36.3)
      - 53.4 (50.5-56.2) [#s]_
      - 89.4 (85.2-90)
      - 1145 / 1917
      - 1.00
      - 2.61 / 1.68
    * - 46,656 hexahedra, plastic, viscous hourglass
      - 22.6 (21.9-24.5) [#s]_
      - 41.3 (40.8-42.7)
      - 68.9 (68.8-71.9)
      - 885 / 1476
      - 1.00
      - 3.05 / 1.67
    * - 48,000 tetrahedra, plastic
      - 15 (14.6-15.2)
      - 27 (26.1-27.1)
      - 9.81 (9.26-9.84)
      - 563 / 204
      - 0.58
      - 1.12 / 0.62
    * - 6,000 tetrahedra of 10 nodes, plastic
      - 9.91 (9-10.1) [#s]_
      - 15.4 (14.8-15.4)
      - 6.86 (6.68-7.05)
      - 2568 / 1144
      - 0.70
      - 0.99 / 0.63
    * - 10,000 shells, 8 plies
      - 16.3 (15.8-16.8)
      - 23.9 (23.1-24.1)
      - 11.6 (10.6-11.6)
      - 2389 / 1160
      - 1.00
      - 0.71 / 0.49
    * - 40,000 shells, contact TYPE7
      - 35.9 (35.7-36.1)
      - 50.2 (50-50.3)
      - 63.1 (61.9-66)
      - 1256 / 1577
      - 1.00
      - 1.74 / 1.25
    * - 40,000 shells, contact TYPE25
      - 51.6 (48.3-52.5)
      - 69.2 (68.2-72.6)
      - 55.9 (55.6-56.1)
      - 1730 / 1398
      - 1.15
      - 0.88 / 0.70
    * - two tied sheets, 40,000 shells
      - 32 (31.8-49) [#s]_
      - 51.6 (51.1-51.7)
      - 47.1 (46.4-47.4)
      - 1290 / 1177
      - 1.00
      - 1.47 / 0.91

.. end speed1

.. [#s] Largest minus smallest above 10 % of the median.

**Both compute the same.** The next table compares the energies and the displacement of one node close to the end of the run. The internal energy is without hourglass energy, which OpenRadioss does not report for ``Ishell = 24``.
The larger differences belong to the pairs with different elements and to contact, where nodes hit and leave again and again. In single precision OpenRadioss gets the same numbers to three digits, except for the internal energy of
the elastic hexahedra, which is 7 % higher at strains of 1e-4. Its contact energy leaves out most of what the damping of ``TYPE7`` takes, so contact energies are not compared.

.. table same

.. list-table:: OpenRadioss double / crashproof near the end of the run, and the differences
    :header-rows: 1

    * - Case
      - Internal energy, J
      - Kinetic energy, J
      - Displacement of one node, mm
      - Internal
      - Kinetic
      - Displacement
    * - 40,000 shells, elastic
      - 0.02468 / 0.02468
      - 0.03106 / 0.03124
      - 0.005163 / 0.005163
      - 0.00061 %
      - 0.57 %
      - 0.00034 %
    * - 40,000 shells, plastic
      - 1.643e+04 / 1.643e+04
      - 231.2 / 231.2
      - 6.36 / 6.36
      - 0.00056 %
      - 5.8e-05 %
      - 7.7e-06 %
    * - 40,000 shells, fully integrated, elastic
      - 0.04912 / 0.04909
      - 0.006838 / 0.006851
      - 0.03893 / 0.03908
      - -0.053 %
      - 0.2 %
      - 0.41 %
    * - 40,000 shells, fully integrated, plastic
      - 1.016e+04 / 1.017e+04
      - 331.3 / 330.6
      - 4.314 / 4.315
      - 0.018 %
      - -0.2 %
      - 0.019 %
    * - 46,656 hexahedra, elastic
      - 0.0151 / 0.01509
      - 0.005953 / 0.005954
      - 0.0005692 / 0.0005692
      - -0.066 %
      - 0.0058 %
      - 0.0029 %
    * - 46,656 hexahedra, plastic
      - 7.228e+04 / 7.228e+04
      - 175.5 / 175.6
      - 1.558 / 1.558
      - 0.0058 %
      - 0.064 %
      - 0.0056 %
    * - 46,656 hexahedra, plastic, viscous hourglass
      - 7.228e+04 / 7.228e+04
      - 175.6 / 175.6
      - 1.558 / 1.558
      - 0.0029 %
      - 0.008 %
      - 0.00011 %
    * - 48,000 tetrahedra, plastic
      - 1.594e+04 / 1.594e+04
      - 9.396 / 9.357
      - 1.087 / 1.087
      - 0.0039 %
      - -0.41 %
      - 0.00047 %
    * - 6,000 tetrahedra of 10 nodes, plastic
      - 467.2 / 467.2
      - 0.3541 / 0.358
      - 0.1551 / 0.1551
      - 0.00066 %
      - 1.1 %
      - 0.044 %
    * - 10,000 shells, 8 plies
      - 1011 / 1010
      - 5.274 / 5.19
      - 1.084 / 1.084
      - -0.12 %
      - -1.6 %
      - 0.094 %
    * - 40,000 shells, contact TYPE7
      - 0.9957 / 0.9981
      - 2.03 / 2.155
      - 0.0683 / 0.06763
      - 0.24 %
      - 6.2 %
      - 1 %
    * - 40,000 shells, contact TYPE25
      - 1.43 / 1.113
      - 2.244 / 2.24
      - 0.0707 / 0.06854
      - -22 %
      - -0.17 %
      - 3.1 %
    * - two tied sheets, 40,000 shells
      - 7855 / 7857
      - 749.7 / 749.7
      - 3.24 / 3.24
      - 0.032 %
      - 0.00083 %
      - 0.00012 %

.. end same

**Where crashproof is slower, and why** (8 processors, milliseconds per increment)

- *Hexahedra*, 9.6 against 6.2 elastic and 13.4 against 8.1 plastic. The vector loops of ``Hex8R`` take only the mean gradients of Abaqus decks (``gradient='fb'``,
  :ref:`compiled-vector-loops`). The one-point gradients of Radioss decks run one element at a time. On the same mesh the elements take 8.9 ms with these loops and 2.6 ms
  with the vector loops (plastic: 11.5 and 3.3), with a smaller increment, because the two element settings have different bounds.
- *Elastic shells*, 3.7 against 3.2. OpenRadioss replaces the points of an elastic shell by one global integration (its starter says so); crashproof computes all five.
- *Contact* ``TYPE7``, 12.6 against 9.9. The interface alone takes 4.3 ms, that of OpenRadioss 1.5 ms and 0.5 ms for its search. ``TYPE7`` of crashproof
  evaluates all pairs in every increment, ``TYPE25`` only those that can touch (:ref:`compiled-near-pairs`) and takes 2.9 ms, against 4.9 ms in OpenRadioss.
- *Tetrahedra* for the same model time. An increment takes 1.7 against 4.1 ms, but it is smaller by a factor of 0.58. The increments fit a characteristic length equal to the smallest height of
  the tetrahedron in OpenRadioss, and to that height over the square root of three in crashproof. For ten nodes the factor is 0.70.
- *Single precision*. It takes OpenRadioss to 0.6 to 0.85 of its time in double precision. crashproof has no such path for its crash elements, so for the same model time it is slower than the
  single precision program in eight of the thirteen cases, and than the double precision one in five.

**Where it is faster.** Plastic shells take OpenRadioss 12.4 ms. With the radial return (``Iplas = 2``) in place of three Newton iterations they take 7.8 ms, and crashproof 6.7 ms:
most of the difference is that iteration. A hardening exponent of one, which spares crashproof its powers (6.6 ms), changes nothing in OpenRadioss (12.1 ms). The fully integrated shell does the return at 20 points
and shows the same, 48.7 against 14.6 ms. Why it also takes longer in the elastic case was not found from outside.

**Time step factor.** 0.9 is the default of OpenRadioss and of crashproof for Radioss decks; for Abaqus decks crashproof takes 1. With 1 in both codes the increments grow by 11 to 13 %, the time per increment stays, and the energies change by
9 % at most in OpenRadioss (contact ``TYPE25``) and 2 % in crashproof. The hexahedra are the exception, in both codes: the elastic block becomes unstable (one run each), and with ``Isolid = 1`` the plastic block of crashproof does too.

**A pile of sheets with** ``TYPE25`` **is not in the table.** Ten sheets thrown at each other, the contact case of the comparison with Abaqus/Explicit, fail in crashproof with the default law of ``TYPE25``, which follows
OpenRadioss: from three sheets on, where a sheet has contact on both sides, the contact gives back energy that it never took, and the kinetic energy grows without bound, in torch and compiled alike and also with smaller increments.
OpenRadioss stays bounded and loses 9 to 18 % of the energy of three and four sheets. ``penetration_jump='shift'`` with ``crossing='passage'`` (:doc:`contact`) keeps the runs of crashproof bounded, but the reader of Radioss decks does not set them.
``verif/crash/cpu_openradioss/pile.py`` repeats this. The cases of the table are five separate pairs of sheets, pressed together by constant forces.

.. number 9.6 = speed hex_el 8 crashproof ms
.. number 6.2 = speed hex_el 8 or-dp ms
.. number 13.4 = speed hex_pl 8 crashproof ms
.. number 8.1 = speed hex_pl 8 or-dp ms
.. number 8.9 = speed hex_el 8 crashproof parts ELEMENT
.. number 2.6 = speed hex_el 8 crashproof+abaqus parts ELEMENT
.. number 11.5 = speed hex_pl 8 crashproof parts ELEMENT
.. number 3.3 = speed hex_pl 8 crashproof+abaqus parts ELEMENT
.. number 3.7 = speed qeph_el 8 crashproof ms
.. number 3.2 = speed qeph_el 8 or-dp ms
.. number 12.6 = speed contact7 8 crashproof ms
.. number 9.9 = speed contact7 8 or-dp ms
.. number 4.3 = speed contact7 8 crashproof parts CONTACT
.. number 1.5 = speed contact7 8 or-dp parts CONTFOR
.. number 0.5 = speed contact7 8 or-dp parts CONTSORT
.. number 2.9 = speed contact25 8 crashproof parts CONTACT
.. number 4.9 = speed contact25 8 or-dp parts CONTFOR
.. number 1.7 = speed tet_pl 8 crashproof ms
.. number 4.1 = speed tet_pl 8 or-dp ms
.. number 12.4 = speed qeph_pl 8 or-dp ms
.. number 7.8 = speed qeph_radial 8 or-dp ms
.. number 6.7 = speed qeph_radial 8 crashproof ms
.. number 6.6 = speed qeph_lin 8 crashproof ms
.. number 12.1 = speed qeph_lin 8 or-dp ms
.. number 48.7 = speed qbat_pl 8 or-dp ms
.. number 14.6 = speed qbat_pl 8 crashproof ms
