Features at a glance
====================

What the general solver has, the keyword that brings it from a deck, the class
that implements it and where it was checked. **The tables were checked by hand
against the code at commit** ``5aaa0e3`` **(December 2026).** When a feature is
added, add its row and update the commit.

Which features run in the device-time mode, in batches and in several processes, and why
others do not, is in :doc:`what_runs`, a page that a script writes from the code.

How to read the columns:

* *OpenRadioss*, *Abaqus*: the keyword that the readers map
  (:doc:`explicit_radioss_decks`, :doc:`explicit_abaqus_decks`). "By hand"
  means that the feature exists but no reader builds it. A dash means that
  there is no mapping.
* *Compiled*: there is a compiled CPU and CUDA version of the object, or, for
  objects that only read or prescribe nodal quantities, it works beside
  compiled blocks. "No" means that it runs in torch, also in a model with
  compiled blocks. The limits are in :doc:`compiled_blocks`. A "no" also keeps a
  model out of the device-time mode and of CUDA graphs, except for pressure loads, rigid walls, damping and
  pretension (:ref:`compiled-device-time`).
* *Several GPUs*: accepted by the domain decomposition
  (:doc:`explicit_distributed`). "Yes" alone means that the work is divided
  among the processes. "Yes, repeated" means that every process evaluates the
  whole object, so it does not get faster with more GPUs.
  With contacts, the device-time mode and CUDA graphs (``nccl``) need every contact
  to be a compiled TYPE7, TYPE24 or TYPE25.
* *Verified in*: the section of :doc:`explicit_verification` and the main unit
  tests in ``tests/``.


Elements
--------

.. list-table::
    :header-rows: 1
    :widths: 20 16 16 22 10 8 18

    * - Feature
      - OpenRadioss
      - Abaqus
      - crashproof
      - Compiled
      - Several GPUs
      - Verified in
    * - 4-node shell, one point, Belytschko-Tsay hourglass
      - ``/SHELL``, ``Ishell`` 1, 4
      - ``S4R``, ``S4RS``
      - :class:`~crashproof.explicit.shell4.Shell4`
      - yes
      - yes
      - Shells; ``test_shell4``, ``test_fused_shell``
    * - 4-node shell, physical stabilisation (QEPH)
      - ``Ishell`` 24, ``Idrill``
      - --
      - :class:`~crashproof.explicit.shell4.ShellQEPH`
      - yes
      - yes
      - Shells; ``test_shell4``, ``test_qeph_drilling``
    * - 4-node shell, 2 x 2 points
      - not mapped (``Ishell`` 12 by hand)
      - ``S4`` (approximated)
      - :class:`~crashproof.explicit.shell4fi.Shell4FI`
      - no
      - yes
      - Shells; ``test_shell4fi``
    * - 3-node shell
      - ``/SH3N``, ``Ish3n`` 1, 2
      - ``S3``, ``S3R`` (approximated)
      - :class:`~crashproof.explicit.shell3.Shell3`
      - yes, not with the time step on damaged moduli
      - yes
      - Shells; ``test_shell3``, ``test_fused_shell3``
    * - 8-node solid-shell
      - ``/PROP/TSHELL``, ``Isolid`` 15
      - ``SC8R``
      - :class:`~crashproof.explicit.tshell.TShell8`
      - yes
      - yes
      - Solids; ``test_tshell``
    * - 8-node solid, one point
      - ``/BRICK``, ``Isolid`` 1, 24
      - ``C3D8R``, ``C3D8`` (approximated)
      - :class:`~crashproof.explicit.hex8r.Hex8R`
      - yes
      - yes
      - Solids; ``test_hex8r``, ``test_fused_solid``
    * - 4-node tetrahedron
      - ``/TETRA4``, ``Itetra4`` 1000, 3
      - ``C3D4``
      - :class:`~crashproof.explicit.tetpenta.Tet4`
      - yes
      - yes
      - Solids; ``test_tetpenta``
    * - 10-node composite tetrahedron
      - ``/TETRA10``
      - ``C3D10`` (approximated, on request)
      - :class:`~crashproof.explicit.tetpenta.Tet10M`
      - yes
      - yes
      - Solids; ``test_tetpenta``
    * - 6-node wedge
      - ``/PENTA6``
      - ``C3D6`` (approximated)
      - :class:`~crashproof.explicit.tetpenta.Penta6`
      - yes
      - yes
      - Solids; ``test_tetpenta``
    * - 8-node cohesive element
      - not mapped (LAW117 by hand)
      - ``COH3D8``
      - :class:`~crashproof.explicit.cohesive.Cohesive8`
      - yes
      - yes, repeated
      - Solids; ``test_cohesive``
    * - Resultant beam
      - ``/BEAM``, ``/PROP/BEAM``
      - ``B31`` with ``*BEAM GENERAL SECTION``
      - :class:`~crashproof.explicit.beam.Beam`
      - yes; not released ends with plasticity, ``twist_axial`` or the section axes of ``B31``
      - yes, repeated
      - Solids (line elements); ``test_beam``, ``test_line_readers``, ``test_fused_line``
    * - Integrated (fibre) beam
      - ``/BEAM``, ``/PROP/TYPE18``
      - ``B31``, ``PIPE31`` with ``*BEAM SECTION``
      - :class:`~crashproof.explicit.fibre_beam.FibreBeam`
      - yes; not released ends
      - yes, repeated
      - Solids (line elements); ``test_fibre_beam``, ``test_line_readers``, ``test_fused_line``
    * - Quadratic beam
      - none
      - ``B32``
      - :class:`~crashproof.explicit.quadratic_beam.QuadraticBeam`
      - no
      - yes, repeated
      - Solids (line elements); ``test_quadratic_beam``, ``test_line_readers``
    * - Truss
      - ``/TRUSS``, ``/PROP/TRUSS``
      - ``T3D2``
      - :class:`~crashproof.explicit.truss.Truss`
      - yes
      - yes, repeated
      - Solids (line elements); ``test_truss``, ``test_line_readers``, ``test_fused_line``
    * - Axial spring, dashpot
      - ``/SPRING``, ``/PROP/SPRING``
      - ``SPRINGA``, ``DASHPOTA``
      - :class:`~crashproof.explicit.spring.Spring4`
      - yes
      - yes, repeated
      - Solids (line elements); ``test_spring``, ``test_spring_massless``, ``test_fused_line``, ``test_fused_joint``
    * - Beam-type spring, six laws
      - ``/PROP/SPR_BEAM``
      - --
      - :class:`~crashproof.explicit.spring.Spring13`
      - yes
      - yes, repeated
      - Solids (line elements); ``test_spring``, ``test_fused_line``
    * - Penalty joints
      - not mapped (``/PROP/KJOINT2`` by hand)
      - --
      - :class:`~crashproof.explicit.joints.KJoint2`
      - no
      - yes, repeated
      - ``test_joints``


Materials
---------

A material runs on several GPUs if its element does, the honeycomb block with
material axes, ``Hex8RAxes``, included. Beams and trusses have the
laws of :doc:`beams_springs`: elastic, Johnson-Cook and, except for the resultant
beam, tabulated hardening.

.. list-table::
    :header-rows: 1
    :widths: 20 16 16 22 10 18

    * - Feature
      - OpenRadioss
      - Abaqus
      - crashproof
      - Compiled
      - Verified in
    * - Elastic, plane stress and solid
      - ``ELAST``
      - ``*ELASTIC``
      - :class:`~crashproof.explicit.plane_stress.ElasticPlaneStress`, :class:`~crashproof.explicit.hex8r.ElasticSolid`
      - yes
      - ``test_plane_stress``, ``test_hex8r``
    * - Johnson-Cook plasticity, adiabatic heating
      - ``PLAS_JOHNS``
      - ``*PLASTIC, HARDENING=JOHNSON COOK``
      - :class:`~crashproof.explicit.plane_stress.J2JohnsonCookPlaneStress`, :class:`~crashproof.explicit.solid_materials.J2JohnsonCookSolid`, :class:`~crashproof.explicit.plane_stress.AdiabaticHeating`
      - yes
      - Materials; ``test_plane_stress``
    * - Tabulated plasticity
      - ``PLAS_TAB``
      - ``*PLASTIC``
      - :class:`~crashproof.explicit.tabulated.TabulatedJ2PlaneStress`, :class:`~crashproof.explicit.tabulated.TabulatedJ2Solid`
      - up to 16 rate curves
      - Materials; ``test_tabulated``
    * - Anisotropic sheet: Hill 1948, Barlat 1989, Yld2000-2d
      - ``HILL``, ``HILL_TAB``, ``BARLAT3``, ``BARLAT2000``
      - --
      - :class:`~crashproof.explicit.anisotropic.AnisotropicPlaneStress`
      - yes
      - Materials; ``test_anisotropic``, ``test_fused_shell3``
    * - Hyperelastic: polynomial, Ogden, Arruda-Boyce
      - ``LAW42`` (Ogden)
      - ``*HYPERELASTIC``
      - :class:`~crashproof.explicit.hyperelastic.PolynomialHyperelastic`, :class:`~crashproof.explicit.hyperelastic.OgdenHyperelastic`, :class:`~crashproof.explicit.hyperelastic.ArrudaBoyceHyperelastic`
      - yes, not on ``TShell8``
      - Materials; ``test_hyperelastic``, ``test_fused_hyper``
    * - Viscoelastic (Prony), Mullins effect
      - ``LAW34``, viscous terms of ``LAW42``
      - ``*VISCOELASTIC``, ``*MULLINS EFFECT``
      - :class:`~crashproof.explicit.hyperelastic.Viscoelastic`, :class:`~crashproof.explicit.hyperelastic.Mullins`
      - yes, on a hyperelastic base not on ``TShell8``
      - Materials; ``test_hyperelastic``
    * - Tabulated foam, honeycomb
      - ``LAW70``, ``LAW28``
      - --
      - :class:`~crashproof.explicit.foam.TabulatedFoam`, :class:`~crashproof.explicit.foam.Honeycomb`
      - on ``Hex8R``, ``Hex8RAxes``, ``Tet4`` (element pressure)
      - Materials; ``test_foam``, ``test_fused_foam``
    * - Layered shell section
      - ``/PROP/TYPE11``
      - ``*SHELL SECTION, COMPOSITE``
      - :class:`~crashproof.explicit.composite.LayeredSection`
      - up to 32 points, 4 ply materials
      - Shells; ``test_composite``, ``test_fused_composite``
    * - Orthotropic ply
      - --
      - ``*ELASTIC, TYPE=LAMINA``
      - :class:`~crashproof.explicit.composite.OrthotropicPlaneStress`
      - yes
      - ``test_composite_shell``
    * - Tsai-Wu ply
      - ``COMPSH``
      - --
      - :class:`~crashproof.explicit.composite.TsaiWuCompSh`
      - yes
      - Shells; ``test_composite``
    * - Progressive ply damage: Hashin, Puck
      - --
      - ``*DAMAGE INITIATION, CRITERION=HASHIN`` (Puck by hand)
      - :class:`~crashproof.explicit.ply_damage.PlyDamage`
      - Hashin; Puck in closed form
      - Shells, Materials; ``test_ply_damage``, ``test_fused_plydamage``
    * - ccf3d ply, plane stress
      - --
      - --
      - :class:`~crashproof.explicit.composite.CCF3DPlaneStress`
      - yes
      - Shells; ``test_fused_ccf3d``
    * - Cohesive law, BK or power law
      - not mapped (LAW117 by hand)
      - ``*DAMAGE INITIATION, CRITERION=QUADS``
      - :class:`~crashproof.explicit.cohesive.BilinearTractionSeparation`
      - yes
      - Solids; ``test_cohesive``


Failure and deletion
--------------------

The criteria act through :class:`~crashproof.explicit.failure.FailureMaterial`
(:doc:`failure`).

.. list-table::
    :header-rows: 1
    :widths: 20 16 16 22 10 18

    * - Feature
      - OpenRadioss
      - Abaqus
      - crashproof
      - Compiled
      - Verified in
    * - Ductile, shear and Johnson-Cook damage with evolution
      - --
      - ``*DAMAGE INITIATION``, ``*DAMAGE EVOLUTION``
      - :class:`~crashproof.explicit.ductile.DuctileDamage`
      - one per material, J2 and anisotropic sheet
      - Materials; ``test_ductile``
    * - Johnson-Cook failure strain
      - ``/FAIL/JOHNSON``
      - --
      - :class:`~crashproof.explicit.failure.JohnsonCookFailure`
      - yes
      - Materials; ``test_failure``, ``test_fused_fail``
    * - Tabulated failure strain
      - ``/FAIL/TAB1``, ``/FAIL/TAB``
      - --
      - :class:`~crashproof.explicit.failure.TabulatedFailure`
      - yes
      - ``test_failure``, ``test_fused_fail``
    * - Biquadratic failure strain
      - ``/FAIL/BIQUAD``
      - --
      - :class:`~crashproof.explicit.failure.BiquadFailure`
      - yes
      - Solids; ``test_failure``, ``test_fused_fail``
    * - Cockcroft-Latham
      - ``/FAIL/COCKCROFT``
      - --
      - :class:`~crashproof.explicit.failure.CockcroftLathamFailure`
      - yes
      - Solids; ``test_failure``, ``test_fused_fail``
    * - Forming limit diagram (shells)
      - ``/FAIL/FLD``
      - --
      - :class:`~crashproof.explicit.failure.FLDFailure`
      - yes
      - Shells; ``test_failure``, ``test_fused_shell_fail``
    * - Deletion by time step
      - not mapped (``/DT/SHELL/DEL`` by hand)
      - --
      - :func:`~crashproof.explicit.shell4.set_dt_delete`, :class:`~crashproof.explicit.failure.TimeStepErosion`
      - shells
      - Shells; ``test_dt_delete``


Constraints, walls and contact
------------------------------

.. list-table::
    :header-rows: 1
    :widths: 20 16 16 22 10 8 18

    * - Feature
      - OpenRadioss
      - Abaqus
      - crashproof
      - Compiled
      - Several GPUs
      - Verified in
    * - Rigid body
      - ``/RBODY``
      - ``*RIGID BODY``
      - :class:`~crashproof.explicit.rigid.RigidBody`
      - yes
      - yes, repeated
      - Constraints; ``test_rigid``, ``test_fused_rigid``
    * - Rigid element (RBE2)
      - not mapped
      - ``*COUPLING`` + ``*KINEMATIC``, ``*MPC``
      - :class:`~crashproof.explicit.rbe.RBE2`
      - yes
      - yes, repeated; compiled version not run on CUDA
      - Constraints; ``test_rbe``, ``test_fused_rbe2_gravity``
    * - Interpolation element (RBE3)
      - not mapped
      - ``*COUPLING`` + ``*DISTRIBUTING``
      - :class:`~crashproof.explicit.rbe.RBE3`
      - yes
      - yes, repeated; compiled version not run on CUDA
      - Constraints; ``test_rbe``, ``test_fused_rbe3``
    * - Tied interface
      - ``/INTER/TYPE2``
      - ``*TIE``
      - :class:`~crashproof.explicit.tied.TiedType2`
      - yes
      - yes, repeated
      - Constraints; ``test_tied``, ``test_fused_tied``
    * - Tied interface with rupture
      - ``/INTER/TYPE2``, ``Spotflag`` 20-22
      - --
      - :class:`~crashproof.explicit.tied_rupture.TiedType2Rupture`
      - yes
      - yes, repeated
      - Constraints; ``test_tied_rupture``, ``test_radioss_type2``, ``test_fused_joint``
    * - Connectors between two nodes
      - --
      - ``CONN3D2`` with ``CARTESIAN``, ``CARDAN``, ``ROTATION``
      - :class:`~crashproof.explicit.connector.Connectors`
      - yes
      - yes, not run on CUDA
      - Constraints; ``test_connector``, ``test_connector_step``
    * - Mesh-independent fasteners
      - --
      - ``*FASTENER``, ``*CONNECTOR BEHAVIOR``
      - :class:`~crashproof.explicit.fastener.Fasteners`, :class:`~crashproof.explicit.fastener.FastenerLaw`
      - yes
      - yes, repeated
      - Constraints; ``test_fastener``, ``test_fastener_reader``, ``test_fused_joint``
    * - Bolt pretension
      - ``/PRELOAD``, ``/PRELOAD/AXIAL``
      - refused, with the routes
      - :class:`~crashproof.explicit.pretension.PretensionSection`
      - yes
      - yes, repeated
      - Constraints; ``test_pretension``, ``test_fused_joint``
    * - Rigid walls: plane, cylinder, sphere, parallelogram
      - ``/RWALL``
      - --
      - :class:`~crashproof.explicit.rwall.RigidWallPlane`, :class:`~crashproof.explicit.rwall_shapes.RigidWallCylinder`, :class:`~crashproof.explicit.rwall_shapes.RigidWallSphere`, :class:`~crashproof.explicit.rwall_shapes.RigidWallParallelogram`
      - no
      - yes, repeated
      - Constraints; ``test_rwall``, ``test_rwall_shapes``, ``test_device_loads``
    * - Penalty contact, node to surface and self-contact
      - ``/INTER/TYPE7``
      - ``*CONTACT PAIR``
      - :class:`~crashproof.explicit.contact.Type7`
      - yes
      - yes
      - Constraints; ``test_contact``, ``test_fused_contact7``
    * - Penalty contact, stiffness-based, with edges
      - ``/INTER/TYPE25``
      - ``*CONTACT``
      - :class:`~crashproof.explicit.contact.Type25`
      - yes
      - yes
      - Constraints; ``test_contact``, ``test_fused_contact``
    * - Edge-to-edge contact
      - ``/INTER/TYPE11``
      - --
      - :class:`~crashproof.explicit.contact_extra.Type11`
      - no
      - yes
      - Constraints; ``test_contact_extra``
    * - Node to surface with offset
      - ``/INTER/TYPE24``
      - --
      - :class:`~crashproof.explicit.contact_extra.Type24`
      - yes
      - yes
      - Constraints; ``test_contact_extra``, ``test_fused_contact7``
    * - Cohesive contact
      - --
      - ``*COHESIVE BEHAVIOR``
      - :class:`~crashproof.explicit.cohesive_contact.CohesiveContact`
      - yes
      - yes, repeated
      - Constraints; ``test_cohesive_contact``, ``test_fused_joint``


Loads, mass scaling, state and output
-------------------------------------

.. list-table::
    :header-rows: 1
    :widths: 20 16 16 22 10 8 18

    * - Feature
      - OpenRadioss
      - Abaqus
      - crashproof
      - Compiled
      - Several GPUs
      - Verified in
    * - Supports, imposed motions
      - ``/BCS``, ``/IMPDISP``, ``/IMPVEL``
      - ``*BOUNDARY``
      - :class:`~crashproof.explicit.model.Prescribed`
      - yes
      - yes
      - ``test_explicit_framework``, ``test_device_loads``
    * - Nodal loads
      - ``/CLOAD``, ``/GRAV``
      - ``*CLOAD``
      - :class:`~crashproof.explicit.model.Load`
      - yes
      - yes
      - ``test_explicit_framework``, ``test_device_loads``
    * - Follower pressure
      - ``/PLOAD``
      - ``*DSLOAD``, ``*DLOAD``
      - :class:`~crashproof.explicit.pressure.Pressure`
      - no
      - yes, repeated
      - Constraints; ``test_pressure``, ``test_device_loads``
    * - Added nodal mass
      - ``/ADMAS``
      - ``*MASS``
      - ``added_mass``, :func:`~crashproof.explicit.admas.admas_to_added_mass`
      - yes
      - yes
      - ``test_from_radioss_extras``
    * - Conventional mass scaling
      - ``/DT/NODA/CST`` and similar
      - ``*FIXED MASS SCALING``
      - ``dt_min_target``
      - yes
      - yes
      - :doc:`explicit_mass_scaling`; ``test_explicit_framework``
    * - Selective mass scaling
      - ``/AMS``, ``/DT/AMS``
      - --
      - :class:`~crashproof.explicit.ams.AMS`
      - no
      - yes; the system is solved in every process
      - Constraints; ``test_ams``
    * - Nodal time step
      - default with penalty contact
      - --
      - :class:`~crashproof.explicit.nodal_dt.NodalTimeStep`
      - yes
      - yes
      - ``test_nodal_dt``
    * - Warning about a very short increment, with its cause
      - --
      - --
      - :mod:`crashproof.explicit.short_increment`
      - yes; at the regular looks of the host
      - yes
      - ``test_short_increment``
    * - Input that is not finite is refused
      - yes
      - yes; keyword, line and item
      - :mod:`crashproof.explicit.finite`
      - yes
      - yes
      - ``test_finite_input``
    * - Rayleigh damping
      - ``/DAMP`` (helper function)
      - --
      - :class:`~crashproof.explicit.damping.RayleighDamping`
      - no
      - yes
      - Constraints (at ties, RBE2, RBE3); ``test_damping``, ``test_device_hooks``
    * - Dynamic and kinetic relaxation
      - --
      - --
      - :class:`~crashproof.explicit.damping.DynamicRelaxation`, :class:`~crashproof.explicit.damping.KineticRelaxation`
      - no
      - yes; kinetic: repeated
      - ``test_damping``, ``test_device_hooks``
    * - Initial stress, strain, thickness
      - ``/INISHE``, ``/INISH3``, ``/INIBRI``, ``/INISTA``
      - --
      - :class:`~crashproof.explicit.initial_state.InitialState`
      - yes
      - no (refused)
      - ``test_initial_state``
    * - Hand-over of a static preload
      - --
      - state of an Abaqus/Standard run
      - :class:`~crashproof.explicit.handover.PreloadState`
      - yes
      - no (refused)
      - Constraints; ``test_handover_v2``, ``test_handover_line``
    * - Geometric imperfections
      - --
      - --
      - :mod:`~crashproof.explicit.imperfection`
      - yes
      - yes
      - ``test_imperfection``
    * - Section forces
      - ``/SECT`` (helper function)
      - --
      - :class:`~crashproof.explicit.sections.Section`
      - yes
      - no (refused)
      - Decks; ``test_sections``
    * - Sensors, stop criteria
      - ``/SENSOR``, ``/STOP`` (by hand)
      - --
      - :class:`~crashproof.explicit.sensors.Sensor`, :class:`~crashproof.explicit.sensors.StopCriteria`
      - yes
      - yes, repeated; those that switch a part: not in the device-time mode
      - ``test_sensors``, ``test_device_hooks``
    * - Restart
      - --
      - --
      - :class:`~crashproof.explicit.restart.RestartWriter`
      - yes
      - ``save_restart``, one file per process
      - Decks; ``test_restart``, ``test_restart_compiled``
    * - Run folder, JSON and HDF5
      - --
      - ``*OUTPUT``
      - :class:`~crashproof.explicit.agent_output.AgentOutput`
      - yes
      - yes, ``DistributedOutput``
      - Run folders; ``test_results``
    * - Strength assessment, reserve factors
      - --
      - --
      - :class:`~crashproof.explicit.failure_index.StrengthAssessment`
      - yes
      - no (refused)
      - Design checks; ``test_failure_index``
    * - Strains and transverse shear of the S4 of Abaqus/Explicit
      - --
      - ``*ELEMENT, TYPE=S4``
      - ``kinematics='s4'`` of :class:`~crashproof.explicit.shell4fi.Shell4FI`
      - yes (CUDA not run yet)
      - yes
      - 64 given motions, a folded column; ``test_s4_kinematics``
    * - Hourglass control, transverse shear and rotary inertia of S4R
      - --
      - ``S4R``
      - ``Shell4(..., hourglass='abaqus', rotary='scaled', ishell=4)``; :mod:`crashproof.explicit.s4r_hourglass`
      - yes (CUDA not run yet)
      - yes
      - single elements, a plate, a tube; ``test_s4r_hourglass``
    * - Hourglass control of C3D8R
      - --
      - ``C3D8R``, ``HOURGLASS=RELAX STIFFNESS``, ``STIFFNESS``, ``ENHANCED``
      - ``Hex8R(..., hourglass='abaqus' | 'abaqus_stiffness' | 'enhanced')``; :mod:`crashproof.explicit.c3d8r_hourglass`
      - yes (CUDA not run yet)
      - yes
      - single elements, folding strips, a crushed tube; ``test_abaqus_solid_elements``
    * - Ten-node tetrahedron C3D10M
      - --
      - ``C3D10M``
      - :class:`~crashproof.explicit.c3d10m.C3D10M`
      - yes (CUDA not run yet)
      - yes
      - single elements, folding strips, a crushed tube; ``test_abaqus_solid_elements``
    * - Linear bulk viscosity of shells, membrane and bending
      - --
      - ``*BULK VISCOSITY``, ``*SECTION CONTROLS``; on by default
      - :func:`~crashproof.explicit.shell_viscosity.set_shell_viscosity`
      - yes (CUDA not run yet)
      - yes
      - 412 single elements, a folded column; ``test_shell_viscosity``
    * - Shells with their nodes off the mid-surface, with contact
      - --
      - ``OFFSET`` of ``*SHELL SECTION``
      - ``offset`` of the shells, :func:`~crashproof.explicit.offset_surface.set_offset_surface`
      - yes (CUDA not run yet)
      - no (with contact)
      - 240 single elements, two strips, a plate, a crushed angle, a landing ring; ``test_shell_offset``
    * - Linear bulk viscosity of beams and trusses, axial and bending
      - --
      - ``*BULK VISCOSITY``; on by default
      - :func:`~crashproof.explicit.line_viscosity.set_line_viscosity`
      - yes, not ``QuadraticBeam`` (CUDA not run yet)
      - yes
      - 138 single elements; ``test_line_viscosity``
    * - Closer bound of the element time step: solids and layered shells
      - --
      - --
      - :func:`~crashproof.explicit.step_bound.set_step_bound`
      - yes (CUDA not run yet)
      - yes
      - eigenvalues of single elements and small meshes; ``test_step_bound``
    * - Increment from the assembled mesh of the solids (:ref:`global-time-step`)
      - --
      - the global estimator, on by default there
      - :func:`~crashproof.explicit.global_step.set_global_step`
      - yes on the CPU; with CUDA in torch (not run yet)
      - no
      - eigenvalues of meshes, crushed blocks, contact; ``test_global_step``
    * - Transverse shear stiffness of a layered shell from its plies
      - --
      - composite shell sections, ``*TRANSVERSE SHEAR STIFFNESS``
      - ``shear_factor='section'``; :mod:`crashproof.explicit.section_shear`
      - yes
      - yes
      - sandwich beam with shear; ``test_section_shear``
    * - Delamination and core shear in the strength assessment
      - --
      - ``TSHR13``, ``TSHR23`` (stresses)
      - rules ``'interlaminar'``, ``'core_shear'``; :class:`~crashproof.explicit.interlaminar.TransverseShear`
      - yes
      - no (refused)
      - Pagano (1969); ``test_interlaminar``
    * - Quasi-static assessment
      - --
      - --
      - :class:`~crashproof.explicit.quasi_static.QuasiStatic`
      - yes
      - no (refused)
      - Design checks; ``test_quasi_static``
    * - Natural frequencies of the current state
      - --
      - --
      - :func:`~crashproof.explicit.modes.lowest_modes`
      - yes
      - no (refused)
      - Design checks; ``test_modes``
    * - Design study: designs, execution, tables, effects, surfaces, Pareto front (:doc:`design_studies`)
      - placeholders
      - placeholders
      - :class:`~crashproof.study.driver.Study`
      - yes
      - no; one design per process
      - Closed forms; ``test_study``
    * - Batch of several models with one time increment, or each with its own (:doc:`batching`)
      - --
      - --
      - :class:`~crashproof.explicit.batch_models.BatchSolver`
      - yes; compiled blocks shared, hooks per design
      - no
      - Own runs; ``test_batch_models``, ``test_batch_device``
    * - VTK files
      - --
      - --
      - :class:`~crashproof.explicit.vtk_out.VTKWriter`
      - yes
      - no (refused); ``DistributedOutput``
      - ``test_vtk_out``


Coupon solver
-------------

The coupon solver has one element, the C3D8 hexahedron with mean dilatation,
and four materials: isotropic and orthotropic elasticity, J2 perfect plasticity
and ``ccf3d`` (:doc:`materials`). It reads Abaqus decks, applies prescribed
displacements and fixed mass scaling, and runs in torch or compiled on the CPU
and CUDA, one device per run; several coupons can run in one batch
(:doc:`batching`). It was verified against Abaqus/Explicit
(:doc:`verification`).
