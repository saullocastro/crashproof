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
  (``cuda_graph=True``) need the same; an increment recorded once and repeated
  was looked at for stale values in every pair of features that runs here
  (``verif/crash/matrix/guard.py``, on the CPU);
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
    * - ``hex-abaqus``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``hex-enhanced``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``c3d10m``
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
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
    * - ``rbe3``
      - yes
      - yes
      - yes
      - yes
      - yes
      - yes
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
      - no (10)
      - no (10)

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
      - torch (11)
      - no (12)
      - yes
      - no (12)
      - yes
      - no (12)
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
      - yes
      - yes
      - no (13)
      - yes
      - no (14)
    * - ``increment``
      - yes
      - yes
      - yes
      - no (15)
      - yes
      - no (16)
    * - ``increment-apart``
      - yes
      - yes
      - yes
      - no (15)
      - yes
      - no (16)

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
      - yes
      - yes
      - yes
      - yes
      - no (17)
      - no (17)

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
      - no (18)
      - yes
      - no (18)
      - no (19)
      - no (19)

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
      - no (20)
      - no (20)
      - yes
      - yes
    * - ``pretension-line``
      - yes
      - yes
      - no (20)
      - no (20)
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
      - no (21)
      - no (21)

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
      - no (22)
    * - ``gate-load``
      - yes
      - yes
      - yes
      - yes
      - yes
      - no (23)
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
      - no (24)
      - no (25)
      - no (25)
      - yes
      - no (24)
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
      - no (26)
      - no (26)
      - no (27)
      - no (27)
    * - ``strength``
      - yes
      - yes
      - yes
      - yes
      - no (28)
      - no (28)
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
10. block 4: TiePenalty, whose springs join nodes of several partitions and are not evaluated in every process
11. contact TYPE11: Type11 has no compiled version
12. contact Type11 is not compiled
13. contact edges (edge to edge) in a batch of designs
14. contact edges (edge to edge) in a decomposed run
15. contact TYPE25 (its stiffness follows the increment, istf = 8) in a batch of designs
16. contact TYPE25 (its stiffness follows the increment, istf = 8) in a decomposed run
17. block 2: ElementGravity, which weighs the elements of the whole model, but the masses of a process are those of its partition
18. hook NodalContactMassScaling in model.walls has no evaluation on the device
19. hooks in model.walls (NodalContactMassScaling): they may read or change nodes of other partitions
20. PretensionSection in model.walls: it repeats the start of the run with the forces of the preload
21. monitors (Erosion): it would read the nodes and elements of one partition only
22. a contact is switched by a sensor (GatedContact), which a decomposed run evaluates on the host
23. a load or prescribed motion is switched by a sensor, which a decomposed run evaluates on the host
24. selective mass scaling
25. selective mass scaling (model.ams), whose equations join all nodes
26. attached sections (sections.attach_sections)
27. attached sections (sections.attach_sections): a section adds the forces of single elements while a torch block computes them, and its elements would be in several partitions; run in one process, or use the reaction of a support or the force of a rigid wall or body
28. it would judge one partition only
