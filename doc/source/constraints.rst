Rigid bodies, constraints, ties and rigid walls
===============================================

Rigid bodies
------------

A :class:`~crashproof.explicit.rigid.RigidBody` (``/RBODY``) moves a group of
slave nodes as one body carried by a master node. Mass, centre and inertia
tensor come from the slave nodes plus the mass and inertia of the card
(the ``ICoG`` and ``Ispher`` options of OpenRadioss). At every increment the
body collects the forces and moments of its nodes, its translation is
integrated with central differences like any node, and its rotation with an
energy-momentum scheme in the form of Simo and Wong (1991) written on the
staggered grid of the central-difference method: without external moments
the angular momentum is constant exactly and the kinetic energy is conserved
for any increment, so free tumbling, including the unstable spin about the
intermediate axis, is reproduced without drift. The slave velocities are
chord velocities of the rotation, so the body stays exactly rigid.
Boundary conditions and initial velocities act on the master; conditions on
slave nodes are dropped, as OpenRadioss does.

Rigid bodies are the usual way to model impactors, clamps and the plates of
a crush test, and to apply a mass with an initial velocity to a structure.


RBE2, RBE3 and tied interfaces
------------------------------

:class:`~crashproof.explicit.rbe.RBE2` makes dependent nodes follow an
independent node rigidly in a chosen subset of the degrees of freedom, with
their masses and inertias added to the independent node.
:class:`~crashproof.explicit.rbe.RBE3` is an interpolation element: the motion
of a reference node is the weighted least-squares rigid motion of a set of
independent nodes, and a load on the reference node is distributed with the
same weights; it adds no stiffness. Use RBE3 to apply a load or measure a
motion without stiffening the structure, RBE2 for a rigid connection of part
of a mesh.

:class:`~crashproof.explicit.tied.TiedType2` (``/INTER/TYPE2``, kinematic
formulations) ties secondary nodes to their closest main segment, found once
at time 0: their motion is interpolated from the segment nodes and their
force, mass and inertia are transferred to them. It joins non-matching
meshes and models spot welds. With ``rupture=TieRupture(...)`` a tie breaks
when the force it carries meets the normal/shear criterion of spot welds,
:math:`(\langle F_n\rangle/F_{n,max})^a + (F_s/F_{s,max})^b \ge 1` (normal
side from the initial offset, so compression does not break it; optional
exponential filter of the tie forces): the secondary node gets its mass and
inertia back and moves freely. The release is brittle, because a kinematic
tie has no separation on which a softening law could act; joints that soften
are the fasteners (:doc:`fasteners`) and the cohesive contact
(:doc:`cohesive_zone`). The penalty formulations of
TYPE2 (``Spotflag`` 25-28) are not implemented. The OpenRadioss reader maps
``/INTER/TYPE2`` with ``Spotflag`` 0, 2, 4, 5 to ``TiedType2`` (in
``model.rigid``); 1, 25, 27, 28, 30 are reported and read as the standard tie.
``TieRupture`` has no TYPE2 counterpart; set it on the tie after reading
(``model.radioss.ties[id].rupture``) when the force criterion is wanted.

Chained ties are refused when the solver is built, with the node numbers of
the deck: a node may not be tied to a segment whose nodes are secondary nodes
of another tie. Each tie hands the forces of its secondary nodes to its main
nodes once per increment, so the force that arrives at a node tied itself
would be lost. Tie both to the same main surface, or exchange the main and
the secondary side of one tie. This holds for ``/INTER/TYPE2`` and for the
compiled ties; the Abaqus reader puts chained ``*TIE`` in order (below).

Several ties may have main nodes in common. Their forces, moments, masses and
inertias add up, as with one tie that has all the secondary nodes. (Before
2026-12-24 the last tie overwrote the angular acceleration and the inertia of the
common nodes, and the moments of the others were lost.)

A tie may not share nodes with a rigid body either, whichever of the two is set
up first: the body sums the element and contact forces of its nodes, so the
force that a tie hands to a segment on the body would be lost, and a secondary
node on the body would give its force twice. Add the secondary nodes to the slave
nodes of the body (the same connection), or use the penalty tie below, whose
forces the body collects.

A tie may sit on the nodes of an RBE2 or RBE3 (main side). The force
:math:`f_s` and the moment :math:`m_s + d \times f_s` that it hands to these nodes
enter the sums of the element, which passes them on: to the independent node of
an RBE2, to the weighted independent nodes for the reference node of an RBE3
(:func:`~crashproof.explicit.rbe.link_ties`). The solver then sets up and
transfers the ties before the elements, whatever their order in
``model.rigid``, so that the elements also include the tied masses. The tied
(secondary) nodes themselves may not be nodes of such an element. (Before
2026-12-24 the force of such a tie was lost at the dependent nodes.)

**Free rotations and chains.** Sheets that are riveted or glued often lie at the distance of their middle surfaces, and their
nodes keep their own rotations (Abaqus ``*TIE, NO ROTATION``). With ``free_rotation=True`` the offset turns with the main segment and its
moment acts on it, while the rotation of the secondary node stays free; ``Spotflag`` 4 instead holds the offset fixed in space, so two tied sheets
that turn together are strained. In built-up structures the ties also meet: a frame is tied to a clip and the clip to the skin.
:func:`~crashproof.explicit.tie_groups.group_ties` orders such ties in levels (``chain=True``: the refusal above is for ties that stand in the model
without it), holds a node that is tied twice by :class:`~crashproof.explicit.tie_groups.TiePenalty` at its second main surface, and
:class:`~crashproof.explicit.tie_groups.TiedPairs` leaves the joined nodes and segments out of a general contact. The Abaqus reader uses all three.

**Shells tied on solids.** Solid nodes have no rotations, and the offset of the shell nodes turns with the solid only in ties surface to surface without rotations (``average`` with
``free_rotation=True``; ``TYPE=SURFACE TO SURFACE, NO ROTATION``). In the other three types (node to surface with and without rotations, surface to surface with them) it stays fixed in
space: after a rigid turn of 0.5 rad with an offset of 1 mm the shell nodes are 0.28 mm out of place.

**Where a tie without rotations is pinned.** Two shells whose rotations are free are joined by a pin. Its place on the offset between them divides the moment of the force: at the
secondary node all of it goes to the main shell, at the face of the main shell the secondary shell gets the rest. Abaqus takes the face by default for ties node to surface, and so does the reader
(``face`` of :class:`~crashproof.explicit.tied.TiedType2`, half the thickness of the main shell). It decides how a thin clip folds beside its rivet line: with the pin at the node a clip
0.5 thick took 91 J in 1 ms, at the face 137 J, in Abaqus 139 J.

**Ties surface to surface.** With ``average`` of :class:`~crashproof.explicit.tied.TiedType2` a secondary node follows many main nodes, :math:`v_s = \sum_j H_j v_j`, with the weights of
:func:`~crashproof.explicit.tie_groups.surface_average`: on each secondary face the motion of the main surface is projected on the shape functions of that face (dual functions, so each node
gets its own average, without a system of equations), and the faces around a node are weighted with their areas. The weights sum to 1 and give a linear field exactly. Some of them are negative, so the masses are shared by
:math:`|H_j|`, scaled to the mass of the node; ``add_mass`` leaves out the scaling, as Abaqus does. With free rotations the pin is at the reference surface of the main shell: :math:`v_s = \sum_j H_j v_j + \omega_s \times d`.
The Abaqus 2021 Constraints Guide ("Mesh tie constraints") describes an average over a region around the node, and that it can add a little mass. It does not give the weights. They, the mass and the pin are observed: 31 stored scenes
within 1e-6 (``verif/crash/tie_average``).

**TYPE2 with rupture** (``Spotflag`` 20-22, glue and spot welds with
failure): :class:`~crashproof.explicit.tied_rupture.TiedType2Rupture`, a block
of penalty ties between each secondary node and its projection, with the law
of the Reference Guide: the normal and tangential stresses of the tie force
over the area of the node (the quarter areas of its shells) are limited by
:math:`\sigma_{N,max} = F_{scale}(\dot\sigma) f_{sn}(\delta_N)` and
:math:`\sigma_{T,max} = F_{scale}(\dot\sigma) f_{st}(\delta_T)` through the
reduction :math:`Fac = \min(\sigma_{max}^2/\sigma^2, 1)`, and the tie breaks
at ``Max_N_Dist``/``Max_T_Dist`` (``Rupt`` 2) or their quadratic interaction
(``Rupt`` 1); ``Isym`` 1 limits and breaks only in separation; ``Ifiltr``
filters the stresses. The Reference Guide does not say how the tie force is
built nor its stiffness: here an incremental penalty force with the
reduction on the trial stress, stiffness a tenth of the mean nodal stiffness
:math:`E t` of the two sides (``from_radioss.TYPE2_RUPTURE_STFAC``). On a lap
joint (``verif/crash/connectors/tied/or_type2_rupture.py``) OpenRadioss holds
the force at exactly :math:`\sigma_{max} A` and so does this tie (within
2.5-9 %, the overshoot of the trial force at a small limit); a stiffer tie
transmits less than :math:`\sigma_{max} A`, depending on the time step.
Brick-face areas (``Spotflag`` 22) are not computed (the ``Area`` of the card is
used) and the ties carry no moments.
The tie books in its ``eint`` exactly the work of its forces (elastic energy,
limited sliding; the elastic energy at rupture stays in ``eint``). In the
lap-joint runs the energy balance misses 2-5 % of ``ALLWK`` at 1 ms with the
reader's default ``hg_energy='radioss'`` of the shells: that convention
integrates the elastic membrane hourglass work with the end-of-increment
force, as OpenRadioss reports it, which adds `\tfrac12 K\Delta q^2` per
increment once the rupture sets the plates ringing; with
``hg_energy='trapezoid'`` the same motion closes the balance to 0.3 %
(``tests/test_tied_rupture2.py::test_lap_joint_energy_balance``).
Read from the decks that OpenRadioss runs (lap joints with ``Spotflag`` 0 and
4 and with a search distance, an edge joint; ``or_tied_compare.py
--reader``), displacements, reactions and energies agree with OpenRadioss to
3e-7 to 2.4e-5, closer than the hand-built models of the same joints (2.6e-4 for the lap
joint; the cause of that difference was not traced).

A tie without rupture also has a compiled version,
:class:`~crashproof.explicit.fused_tied.FusedTiedType2` (``csrc/fex_tied.h``,
in the rigid-body extension, CPU and CUDA), switched on by
:func:`~crashproof.explicit.fused_rigid.fuse_rigid` (``ties=True``, the
default) or :func:`~crashproof.explicit.fused_tied.fuse_ties`. Its increment
does the operations of the torch tie in the same order (one thread per
secondary node for the velocities and the net forces, one per main node for
the transferred force, moment and inertia, summed over the entries of the
node in the order of ``index_add_``) without host synchronisation and with the
increment in device memory, so tied models (``*TIE`` of
:func:`~crashproof.explicit.from_abaqus.model_from_abaqus`, ``/INTER/TYPE2`` of the
OpenRadioss reader) run in the device-time mode of the solver and its CUDA
graphs when everything else is compiled. Only the interface output sums
(``force`` and the ``/TH/INTER`` impulses) are summed in a different, fixed
order. A tie with ``rupture`` stays in torch (the reason is reported by
:func:`~crashproof.explicit.fused_tied.why_not` and by
``CrashSolver.device_time_support``) and keeps the model in the default mode.

An RBE2 has a compiled version, :class:`~crashproof.explicit.fused_rbe2.FusedRBE2` (:ref:`compiled rigid elements <compiled-rbe2>`), switched on by the same
function. So has an RBE3, :class:`~crashproof.explicit.fused_rbe3.FusedRBE3`; all couplings of
a model are one call (:ref:`compiled couplings <compiled-couplings>`). Its reference node has no mass of its own: a connector or a
spring without mass that stands on it is carried by the independent nodes, and takes its time step from their masses
(:func:`~crashproof.explicit.spring.massless_dt`).

These objects use the interface of the rigid bodies, so they need no change
of the solver; a node may belong to only one of them (the OpenRadioss
hierarchy of constraints is not reproduced and is reported as an error), and
the RBE elements are not combined with selective mass scaling. Joints
between rigid bodies are element blocks
(:class:`~crashproof.explicit.joints.KJoint2`, :doc:`beams_springs`).


Rigid walls
-----------

A rigid wall is a kinematic condition on the half-step velocities of its
secondary nodes, not a penalty force: a node whose predicted position is
behind the wall, and that is not moving away from it, loses its normal
velocity relative to the wall (sliding), takes the wall velocity (tied), or
loses in addition a tangential impulse up to the Coulomb limit (friction).
The wall force is the impulse of these velocity changes over the increment.
The wall is fixed or moves with a wall node of given mass and initial
velocity, which then collects the reaction. Walls act before the rigid
bodies, as in OpenRadioss, and their work enters the external work.

* :class:`~crashproof.explicit.rwall.RigidWallPlane`: infinite plane
  (``/RWALL/PLANE``);
* :class:`~crashproof.explicit.rwall_shapes.RigidWallCylinder`,
  :class:`~crashproof.explicit.rwall_shapes.RigidWallSphere` and
  :class:`~crashproof.explicit.rwall_shapes.RigidWallParallelogram`: infinite
  cylinder, sphere and finite plane (``/RWALL/CYL``, ``/RWALL/SPHER``,
  ``/RWALL/PARAL``). The finite plane also moves a node that it catches
  behind its surface back onto it.

All shapes work in the device-time mode of the solver and in CUDA graphs
(:ref:`compiled-device-time`).

A rigid wall is the cheapest and most robust contact with a rigid
obstacle: it adds no stiffness and so does not limit the time step.


References
----------

- Simo, J. C. and Wong, K. K. (1991). Unconditionally stable algorithms for
  rigid body dynamics that exactly preserve energy and momentum.
  International Journal for Numerical Methods in Engineering, 31(1), 19-52.
  https://doi.org/10.1002/nme.1620310103
