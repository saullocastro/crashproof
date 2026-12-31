What runs with what
===================

Which features run in which ways. **This page is written by a script**
(``verif/crash/matrix/inventory.py table``), which asks the code: for every
feature a small model is built, and the checks of the solver say whether it runs
and, if not, why. ``tests/test_matrix.py`` fails when the code and this page
disagree, or when a new class has no model.

The columns:

* *Compiled*: the part has a compiled version (:doc:`compiled_blocks`). "torch"
  means that it runs in torch, also beside compiled parts;
* *Device time*: one process with ``device_time=True``. CUDA graphs
  (``cuda_graph=True``) need the same;
* *Batch, common increment* and *Batch, device time*: several designs in one
  :class:`~crashproof.explicit.batch_models.BatchSolver` (:doc:`batching`);
* *Several processes*: :class:`~crashproof.explicit.distributed.DistributedSolver`
  with the increment on the host, and in the device-time mode
  (:doc:`explicit_distributed`).

"no" means that the solver refuses the model before the first increment and says
why; the number is that of the note at the end of the page. A restart
(:mod:`crashproof.explicit.restart`) works in all these ways. All runs that are
not refused were compared with torch blocks in one process, alone and in a
design in which every pair of features occurs together
(``verif/crash/matrix/README.md``).

Shell elements
--------------

.. list-table::
    :header-rows: 1
    :widths: 22 13 13 13 13 13 13

    * - Level
      - Compiled
      - Device time
      - Batch, common increment
      - Batch, device time
      - Several processes
      - Several processes, device time
    * - ``shell4``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``shell4-ithick``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``qeph``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``qeph-drill``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``shell4fi``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``shell3``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes

Shell materials (plate of ``Shell4``)
-------------------------------------

.. list-table::
    :header-rows: 1
    :widths: 22 13 13 13 13 13 13

    * - Level
      - Compiled
      - Device time
      - Batch, common increment
      - Batch, device time
      - Several processes
      - Several processes, device time
    * - ``elastic``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``j2``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``j2-rate``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``j2-tab``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``hill``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``barlat89``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``yld2000``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``laminate``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``hashin``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``puck``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``tsaiwu``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``ccf3d``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``jcfail``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``tabfail``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``biquad``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``cockcroft``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``fld``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes

Solid elements
--------------

.. list-table::
    :header-rows: 1
    :widths: 22 13 13 13 13 13 13

    * - Level
      - Compiled
      - Device time
      - Batch, common increment
      - Batch, device time
      - Several processes
      - Several processes, device time
    * - ``hex``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``hex-physical``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``hex-axes``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``tshell``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``tet4``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``tet4-nodal``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``tet10``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``penta6``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``cohesive8``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes

Solid materials (block of ``Hex8R``)
------------------------------------

.. list-table::
    :header-rows: 1
    :widths: 22 13 13 13 13 13 13

    * - Level
      - Compiled
      - Device time
      - Batch, common increment
      - Batch, device time
      - Several processes
      - Several processes, device time
    * - ``elastic``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``j2``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``j2-rate``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``j2-tab``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``foam``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``polynomial``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``ogden``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``arrudaboyce``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``viscoelastic``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``mullins``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``ductile``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``jcfail``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes

Line elements
-------------

.. list-table::
    :header-rows: 1
    :widths: 22 13 13 13 13 13 13

    * - Level
      - Compiled
      - Device time
      - Batch, common increment
      - Batch, device time
      - Several processes
      - Several processes, device time
    * - ``truss``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``beam``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``beam-plastic``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``beam-released``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``fibre``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``quadratic``
      - torch (1)
      - no (2)
      - yes
      - no (2)
      - yes
      - no (2)
    * - ``spring4``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``spring4-massless``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``spring13``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``spring13-massless``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``kjoint``
      - torch (3)
      - no (4)
      - yes
      - no (4)
      - yes
      - no (4)

Joints between surfaces
-----------------------

.. list-table::
    :header-rows: 1
    :widths: 22 13 13 13 13 13 13

    * - Level
      - Compiled
      - Device time
      - Batch, common increment
      - Batch, device time
      - Several processes
      - Several processes, device time
    * - ``fasteners``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``tie-rupture``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``cohesive-contact``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``tie-penalty``
      - torch (5)
      - no (6)
      - yes
      - no (6)
      - no (7)
      - no (7)

Ties and rigid bodies
---------------------

.. list-table::
    :header-rows: 1
    :widths: 22 13 13 13 13 13 13

    * - Level
      - Compiled
      - Device time
      - Batch, common increment
      - Batch, device time
      - Several processes
      - Several processes, device time
    * - ``tied``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``tied-rupture``
      - torch (8)
      - no (9)
      - yes
      - no (9)
      - yes
      - no (9)
    * - ``rigid``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``rigid-moved``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``rbe2``
      - torch (10)
      - no (11)
      - yes
      - no (11)
      - yes
      - no (11)
    * - ``rbe3``
      - torch (12)
      - no (13)
      - yes
      - no (13)
      - yes
      - no (13)
    * - ``tie-chain``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``tie-twice``
      - torch (5)
      - no (6)
      - yes
      - no (6)
      - no (14)
      - no (14)

Contacts (with friction)
------------------------

.. list-table::
    :header-rows: 1
    :widths: 22 13 13 13 13 13 13

    * - Level
      - Compiled
      - Device time
      - Batch, common increment
      - Batch, device time
      - Several processes
      - Several processes, device time
    * - ``type7``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``type11``
      - torch (15)
      - no (16)
      - yes
      - no (16)
      - yes
      - no (16)
    * - ``type24``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``type25``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``general``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``edges``
      - yes
      - no (17)
      - yes
      - no (17)
      - yes
      - no (17)
    * - ``increment``
      - yes
      - no (18)
      - yes
      - no (18)
      - yes
      - no (18)
    * - ``increment-apart``
      - yes
      - no (18)
      - yes
      - no (18)
      - yes
      - no (18)

Loads and prescribed motions
----------------------------

.. list-table::
    :header-rows: 1
    :widths: 22 13 13 13 13 13 13

    * - Level
      - Compiled
      - Device time
      - Batch, common increment
      - Batch, device time
      - Several processes
      - Several processes, device time
    * - ``force``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``force-smooth``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``pressure``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``velocity``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``displacement``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``gravity``
      - torch (19)
      - yes
      - yes
      - yes
      - no (20)
      - no (20)

Rigid walls
-----------

.. list-table::
    :header-rows: 1
    :widths: 22 13 13 13 13 13 13

    * - Level
      - Compiled
      - Device time
      - Batch, common increment
      - Batch, device time
      - Several processes
      - Several processes, device time
    * - ``plane``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``plane-moving``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``sphere``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``cylinder``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``parallelogram``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``mass-scaling-contact``
      - yes
      - no (21)
      - yes
      - no (21)
      - no (22)
      - no (22)

Damping and pretension
----------------------

.. list-table::
    :header-rows: 1
    :widths: 22 13 13 13 13 13 13

    * - Level
      - Compiled
      - Device time
      - Batch, common increment
      - Batch, device time
      - Several processes
      - Several processes, device time
    * - ``rayleigh``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``dynamic``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``kinetic``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``pretension-solid``
      - yes
      - yes
      - no (23)
      - no (23)
      - yes
      - yes
    * - ``pretension-line``
      - yes
      - yes
      - no (23)
      - no (23)
      - yes
      - yes
    * - ``shell-viscosity``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes

Deletion
--------

.. list-table::
    :header-rows: 1
    :widths: 22 13 13 13 13 13 13

    * - Level
      - Compiled
      - Device time
      - Batch, common increment
      - Batch, device time
      - Several processes
      - Several processes, device time
    * - ``eps_max``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``dt-delete``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``dt-damaged``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``dt-erosion``
      - yes
      - yes
      - yes
      - yes
      - no (24)
      - no (24)

Sensors
-------

.. list-table::
    :header-rows: 1
    :widths: 22 13 13 13 13 13 13

    * - Level
      - Compiled
      - Device time
      - Batch, common increment
      - Batch, device time
      - Several processes
      - Several processes, device time
    * - ``gate-contact``
      - yes
      - yes
      - yes
      - yes
      - yes
      - no (25)
    * - ``gate-load``
      - yes
      - yes
      - yes
      - yes
      - yes
      - no (26)
    * - ``stop``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes

Time step
---------

.. list-table::
    :header-rows: 1
    :widths: 22 13 13 13 13 13 13

    * - Level
      - Compiled
      - Device time
      - Batch, common increment
      - Batch, device time
      - Several processes
      - Several processes, device time
    * - ``nodal``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``mass-scaling``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``ams``
      - yes
      - no (27)
      - no (28)
      - no (28)
      - yes
      - no (27)
    * - ``element-bound``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes

Output
------

.. list-table::
    :header-rows: 1
    :widths: 22 13 13 13 13 13 13

    * - Level
      - Compiled
      - Device time
      - Batch, common increment
      - Batch, device time
      - Several processes
      - Several processes, device time
    * - ``section``
      - yes
      - yes
      - no (29)
      - no (29)
      - no (30)
      - no (30)
    * - ``strength``
      - yes
      - yes
      - yes
      - yes
      - no (31)
      - no (31)
    * - ``agent``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``sets``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes

Notes
-----

1. QuadraticBeam: no compiled version of QuadraticBeam
2. block QuadraticBeam is not compiled: no compiled version of QuadraticBeam
3. KJoint2: no compiled version of KJoint2
4. block KJoint2 is not compiled: no compiled version of KJoint2
5. TiePenalty: no compiled version of TiePenalty
6. block TiePenalty is not compiled: no compiled version of TiePenalty
7. block 3: TiePenalty, whose springs join nodes of several partitions and are not evaluated in every process
8. TYPE2: tied interface TYPE2 with rupture (TieRupture) has no compiled version
9. tied interface TYPE2 is not compiled: tied interface TYPE2 with rupture (TieRupture) has no compiled version
10. RBE2: no compiled version
11. rigid body RBE2 is not compiled
12. RBE3: no compiled version
13. rigid body RBE3 is not compiled
14. block 4: TiePenalty, whose springs join nodes of several partitions and are not evaluated in every process
15. contact TYPE11: Type11 has no compiled version
16. contact Type11 is not compiled
17. contact edge to edge (EdgeContact): its deletions and its search need numbers on the host
18. contact whose stiffness follows the increment (istf = 8): it needs the increment on the host
19. ElementGravity: no compiled version of ElementGravity
20. block 2: ElementGravity, which weighs the elements of the whole model, but the masses of a process are those of its partition
21. hook NodalContactMassScaling in model.walls has no evaluation on the device
22. hooks in model.walls (NodalContactMassScaling): they may read or change nodes of other partitions
23. PretensionSection in model.walls: it repeats the start of the run with the forces of the preload
24. monitors (Erosion): it would read the nodes and elements of one partition only
25. a contact is switched by a sensor (GatedContact), which a decomposed run evaluates on the host
26. a load or prescribed motion is switched by a sensor, which a decomposed run evaluates on the host
27. selective mass scaling
28. selective mass scaling (model.ams), whose equations join all nodes
29. attached sections (sections.attach_sections)
30. attached sections (sections.attach_sections): a section adds the forces of single elements while a torch block computes them, and its elements would be in several partitions; run in one process, or use the reaction of a support or the force of a rigid wall or body
31. it would judge one partition only
