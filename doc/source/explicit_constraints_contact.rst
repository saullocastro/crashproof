Constraints, rigid walls and contact
====================================

Three kinds of objects act on the nodes besides the elements: kinematic
constraints, which replace the motion of some nodes by that of others
(``model.rigid``); rigid walls, which act on the velocities of the nodes
that reach them (``model.walls``); and penalty contacts, which add forces
(``model.contacts``). Their places in the increment are given in
:doc:`explicit_overview`.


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
are the fasteners below and the cohesive contact. The penalty formulations of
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
the secondary side of one tie. This holds for ``*TIE`` and ``/INTER/TYPE2``
of the readers and for the compiled ties.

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
:func:`~crashproof.explicit.from_abaqus.from_abaqus`, ``/INTER/TYPE2`` of the
OpenRadioss reader) run in the device-time mode of the solver and its CUDA
graphs when everything else is compiled. Only the interface output sums
(``force`` and the ``/TH/INTER`` impulses) are summed in a different, fixed
order. A tie with ``rupture`` stays in torch (the reason is reported by
:func:`~crashproof.explicit.fused_tied.why_not` and by
``CrashSolver.device_time_support``) and keeps the model in the default mode.

These objects use the interface of the rigid bodies, so they need no change
of the solver; a node may belong to only one of them (the OpenRadioss
hierarchy of constraints is not reproduced and is reported as an error), and
the RBE elements are not combined with selective mass scaling. Joints
between rigid bodies are element blocks
(:class:`~crashproof.explicit.joints.KJoint2`, :doc:`explicit_elements`).


Point fasteners: spot welds and rivets with failure
---------------------------------------------------

:class:`~crashproof.explicit.fastener.Fasteners` joins two or more surfaces
(shell sheets) at points given by coordinates, independent of the meshes, as
the mesh-independent fasteners of Abaqus (``*FASTENER`` with connector
elements). For each fastener the positioning point is projected on the
closest surface (closest point, fastener normal :math:`n` = normal of that
facet) and the line along :math:`n` gives the fastening points on the other
surfaces, sorted along :math:`n` (or in the order given, Abaqus ``UNSORTED``).
Each fastening point is attached to the nodes of its surface near it by a
distributing coupling, with the weights of the Abaqus surface-based coupling:
per facet a participation factor 1 (all nodes inside the radius of
influence), 0 (none inside) or :math:`(r_{infl} - r_{min})/(r_{max} -
r_{min})`, times the tributary nodal area of the facet, times the radial
factor of the weighting method (uniform, linear, quadratic, cubic). The point
follows the weighted centre of its cloud and the finite rotation of the cloud,
updated with the mid-increment spin and the Hughes-Winget formula; a force and
moment at the point go to the cloud nodes as the bolt-pattern distribution
:math:`F_n = \hat w_n (F + (T^{-1}\hat M)\times r_n)` of the Abaqus Theory
Manual. Consecutive fastening points are joined by a connector (one per
layer), a ``CARTESIAN`` connection whose frame turns with the first point:
:math:`u = E(x_b - x_a) - E_0(x_{b0} - x_{a0})`, local 3 the normal.

:class:`~crashproof.explicit.fastener.FastenerLaw` gives the connector the
stiffness :math:`k_s, k_s, k_n` (and optionally :math:`k_r, k_r, k_t` on the
relative rotation) and force-based failure: damage starts when
:math:`(\langle F_n\rangle/F_{n,max})^a + (F_s/F_{s,max})^b \ge 1` on the
effective forces (the Abaqus coupled force criterion with a
``*CONNECTOR POTENTIAL``, and the usual spot-weld criterion). After that the
equivalent force :math:`\bar F` decays with the equivalent motion
:math:`\bar u = |u|` from its value at initiation: linearly to zero over
:math:`\Delta u_f`, along the exponential law of Abaqus, or linearly over
:math:`2G/\bar F_0` (energy form: area :math:`G` under the softening branch).
These are the responses that Abaqus/Explicit 2023 computes for an elastic
connector with ``SOFTENING=LINEAR``, ``EXPONENTIAL`` and ``TYPE=ENERGY``; they
were measured on single connectors because the User's Guide describes the
exponential and energy forms differently (``verif/crash/fastener``).

Damage can also start on the moments (``mr_max`` on the bending moment
magnitude, ``mt_max`` on the torsion moment) and evolve on any set of the six
relative motions (``motion``, e.g. the rotation of component 4 for a
moment-based initiation), with the same softening forms. Only the
``affected`` components are degraded; as in Abaqus (``AFFECTED
COMPONENTS``, default: the components of the initiation criterion, which is
what the reader passes), the others stay elastic, so a fastener that fails in
tension keeps its bending stiffness. At :math:`d = 1` the connector is removed
when all its components with a stiffness are affected (the ``FastenerLaw``
default ``affected='all'``). Checked on single ``CARTESIAN, ROTATION``
connectors against Abaqus/Explicit (moment or force initiation, linear,
exponential and energy softening on the rotation, default and listed affected
components; ``verif/crash/fastener/compare_rot.py``). The energy released by
damage (of the affected components) goes to ``ALLDMD``; the work of the connector to ``ALLIE``; the run folder gets the
force, damage and failure of each connector.

The fastener has no mass, so it cannot limit the time step through a
fictitious mass. Its time step uses the effective masses of the coupled nodes
seen by a force (:math:`(\sum \hat w_n^2/m_n)^{-1}`) and by a moment (largest
eigenvalue of the rotational compliance of the cloud), with the lever arm of
the fastening points, plus by default the element eigenvalue bound of the
shells at those nodes: it bounds the exact critical step of the connector and
does not collapse when the sheets are refined, as the step of a spring with
its own small mass would. A spot weld therefore gets the stiffness one would
give an Abaqus connector.

The Abaqus reader maps ``*FASTENER`` with its ``*FASTENER PROPERTY``,
``*CONNECTOR SECTION`` and ``*CONNECTOR BEHAVIOR`` (elasticity, damage
initiation and evolution) to these blocks (:doc:`explicit_abaqus_decks`).
Not reproduced: ``ATTACHMENT METHOD`` other than face to face, structural
coupling (cloud rotations in the coupling), search-zone fasteners without
listed surfaces, ``BEAM`` MPC fasteners, connector plasticity, friction and
damping, and the internally computed default radius of influence of Abaqus
(crashproof takes the largest of the fastener radius and the distance to the
farthest node of the projection facet: give the radius explicitly).

Bolt pretension
---------------

A :class:`~crashproof.explicit.pretension.PretensionSection` preloads a bolt
and then hands it over to the crash phase, as the prescribed assembly loads
of Abaqus/Standard (Analysis User's Guide 34.5.1, ``*PRE-TENSION SECTION``).
The section cuts the fastener into two parts and gives the cut one degree of
freedom, the tightening adjustment :math:`\delta` (shortening positive):

* :class:`~crashproof.explicit.pretension.ElementCut`: beams and springs, the
  section at the last node of the element, normal from the first to the last
  node (the Abaqus convention for truss and beam elements);
* :class:`~crashproof.explicit.pretension.SurfaceCut`: a solid bolt cut by a
  surface given by its nodes; the *underlying* elements are those given or
  those whose centroid lies on the side opposite to the normal;
* :class:`~crashproof.explicit.pretension.FastenerCut`: a
  :class:`~crashproof.explicit.fastener.Fasteners` connector, whose normal
  force becomes :math:`k_n (u_3 + \delta)`.

The section nodes are duplicated for the underlying elements (ghost nodes
:math:`x_g = x_m + \delta n`, :math:`v_g = v_m + \dot\delta n`, same
rotations); the ghost masses and forces go to the masters, so the nodal
masses are those of the uncut model, and the force carried across the cut is
:math:`T = -\sum_g f_g\cdot n`. The run has two phases:

1. load control, :math:`t < t_{lock}`: a preload force :math:`F(t)` acts on
   :math:`\delta`, integrated as a degree of freedom with the mass of the
   section nodes, :math:`M_\delta \ddot\delta = F - T - \alpha
   M_\delta\dot\delta`, so that :math:`T \to F` (the Abaqus ``*CLOAD`` on
   the pre-tension node). ``damping_ratio`` sets :math:`\alpha` from the
   stiffness of the cut (:math:`EA/L`, spring or connector stiffness, one
   layer of solids). Damp the structure too during this phase
   (:class:`~crashproof.explicit.damping.RayleighDamping` or
   :class:`~crashproof.explicit.damping.DynamicRelaxation` with ``tstop =
   t_lock``), so that the preload ends in a static state;
2. lock, :math:`t \ge t_{lock}`: :math:`\dot\delta = 0` (``*BOUNDARY,
   FIXED`` on the pre-tension node); the bolt is an ordinary deformable part
   and its force changes with the loading of the joint.

``mode='adjust'`` prescribes :math:`\delta(t)` instead (``*BOUNDARY`` on the
pre-tension node) and ``mode='locked'`` starts locked at ``delta0`` (the
hand-over of a state preloaded elsewhere, :doc:`explicit_initial_state`).
The work of the adjustment :math:`\int T\,d\delta` enters ``ALLWK``, so
``ALLKE + ALLIE = ALLWK`` holds through the preload. The run folder gets the
force across the section, the applied force, the adjustment and its work
(``<name>_force``, ``_target``, ``_delta``, ``_work``). Sections are attached
with :func:`~crashproof.explicit.pretension.add_pretension` before the solver
is built; they go in front of the damping objects in ``model.walls``.

As in Abaqus the normal stays that of the initial geometry; the error of a
bolt that rotates by :math:`\theta` is a misfit :math:`\delta \sin\theta`
across the cut (micrometres). Section nodes may not be slaves of rigid
bodies, RBE2 or ties, nor have prescribed motions; contacts keep the master
nodes.

Products and keywords (from the manuals read on hpc12 and the public
OpenRadioss Reference Guide): ``*PRE-TENSION SECTION`` is an Abaqus/Standard
keyword; Abaqus/Explicit 2023 stops on it ("THE PRE-TENSIONSECTION KEYWORD IS
NOT AVAILABLE IN Abaqus/Explicit"), so the Abaqus route to a preloaded crash
run is a Standard preload and an import (``*IMPORT``) or the crashproof
hand-over, and :func:`~crashproof.explicit.from_abaqus.model_from_abaqus`
reports the keyword as an error that names both routes. OpenRadioss has
``/PRELOAD`` (a ``/SECT`` cutting solid elements; force or stress from
``Tstart``, with the element stiffness reduced at ``Tstart`` and restored by
``Tstop``) and ``/PRELOAD/AXIAL`` (sets of beams ``/PROP/TYPE3``, ``TYPE18``,
trusses ``TYPE2`` and springs ``TYPE4``, ``TYPE13``, ``TYPE23``; force
``Preload f(t)`` ramped along ``f``, stiffness reduced during the preload and
reset at its end, ``Damp`` 0 to 1). Their mapping is in
:doc:`explicit_radioss_decks`.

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
  ``/RWALL/PARAL``).

A rigid wall is the cheapest and most robust contact with a rigid
obstacle: it adds no stiffness and so does not limit the time step.


Penalty contact
---------------

The contact interfaces follow the OpenRadioss interfaces of the same type
numbers. All are penalty methods with shell thickness offsets (the gap of a
shell segment is half its thickness on both sides of the mid-surface),
Coulomb friction and a contact time step that enters the increment.

* :class:`~crashproof.explicit.contact.Type7` (``/INTER/TYPE7``): secondary
  nodes against a main surface, with the non-linear penalty of the Radioss
  Theory Manual, `F_n = k_0\, g p / (g - p)`, which stiffens as the gap `g`
  closes (`p` the penetration), viscous contact damping and the viscous or
  incremental friction forms. By default the penetration, normal and
  weights of a quadrilateral segment are blended over its four centre
  sub-triangles as OpenRadioss does, which matters for which way a wall
  folds when a node sits near a diagonal of a flat impactor
  (:ref:`explicit-conventions`). A secondary node listed more than once is used
  once, with a warning (each copy would add its own penalty force); the same
  holds for the node group of TYPE24.
* :class:`~crashproof.explicit.contact.Type25` (``/INTER/TYPE25``): symmetric
  node-to-surface contact between two surfaces or self-contact of one, with
  a linear penalty, optional edge-to-edge contact, a side memory per node
  (a node that crossed a shell mid-surface in one increment is pushed back,
  not through) and a stiffness blend after a sudden deep penetration, so
  that such an event creates no force jump (it does create or lose stored
  energy, see below). The automatic self-contact of a crush analysis.
* :class:`~crashproof.explicit.contact_extra.Type11` (``/INTER/TYPE11``):
  edge-to-edge contact between line sets (beams, springs, shell edges).
* :class:`~crashproof.explicit.contact_extra.Type24` (``/INTER/TYPE24``):
  general penalty contact with the gap, stiffness and penetration rules of
  that interface.

Segments of eroded elements are switched off (``Idel``). The search is a
sort-based spatial hash rebuilt with a margin; the closest segment of each
node is a scatter minimum and the nodal forces are summed by sorting the
contributions and a segmented sum, so the result does not depend on the
order of the operations (:func:`~crashproof.explicit.contact.box_candidates`,
:func:`~crashproof.explicit.contact.segmented_sum`).
The node-to-segment projections of the candidate pairs (about 1.6 kB of
temporaries per pair) are evaluated in chunks of ``contact.CHUNK`` pairs
(262,144), which bounds the memory of large models without changing a bit of
the results: on the 30,744-shell crash tube (728,000 TYPE25 candidates) the
peak memory of a CPU run falls from 2.8 to 1.2 GB.

**Solid faces in TYPE25 and TYPE24.** The contact with a solid face is one sided: a node
below its plane, down to half the face size `l`, is pushed out along the
normal. The face must be in front of the node
(:func:`~crashproof.explicit.contact.in_front`): the node projects on it, or
lies beside its border by at most `0.01\,l` (nodes flush with the border stay
in contact while the parts strain), and its penetration is the depth below the
plane. At an edge shared with a neighbour of the same surface the node may lie
in the wedge below a concave edge (a facetted hole), where it projects on
neither face; at a free border or a sharp convex edge it may not. Until
2026-12 a node up to `l/2` beside the face counted as penetrating by its lateral
distance; with ``penetration_jump=False`` that destroyed the energy balance of
two pressed blocks (error of 19 % to more than 100 % of the work, now below
0.4 %; ``tests/test_contact_beside.py``, ``tests/test_handover_type25.py``).
TYPE24 follows the same rule. It also keeps the face that a node is in contact
with at any depth; that face is released when the node is beside the border of
the surface, and kept, with the depth below its plane as the penetration, when a
node deeper than `l/2` slides past an edge shared with a neighbour.

**One or two passes in TYPE25.** By default the nodes of each surface are
checked against the segments of the other one. ``one_sided=True`` (torch and
compiled; not an OpenRadioss option) keeps the first pass only, the nodes of
``surf1`` against ``surf2``, as TYPE7 does. Use it to continue a state of a
one-sided contact whose clamping force matters
(:doc:`explicit_initial_state`), with the finer mesh as ``surf1``: nodes of
``surf2`` are then free to pass through ``surf1``.

**Penetration jumps of TYPE25.** When the selected segment of a node changes
(another segment of a fold, a thicker or thinner shell, a deleted segment),
its penetration can grow or fall by more than the normal motion of the
increment. The default law (``penetration_jump=True``, as OpenRadioss)
blends the stiffness so that the force does not jump; the stored energy
`\tfrac12 k p^2` still grows at a jump without normal work and is lost at a
drop. On the composite crash tube with time-step deletion the two did not
cancel (contact residual ALLCT minus stored, damping and friction energy
about -1.7e4 mJ at 1 ms). ``penetration_jump='shift'`` (off by default,
torch and compiled) moves the part of a jump or drop that is not normal
motion into a shift ``s`` of the penetration reference: the force acts on
``e = p - s``, which changes only with the normal motion, and the stiffness
keeps its value, so a jump neither stores nor loses energy (to an error of
order `F v_n \Delta t` at the increment of the switch). After a drop the
gap of the node is extended by the drop (at most by the largest gap of the
interface, which the candidate search adds to its reach) so that the pair
is kept until ``e`` returns to zero by normal motion; a pair without force
keeps no side memory
(:meth:`~crashproof.explicit.contact.Type25._jump_shift`,
``tests/test_contact_jump_shift.py``). This rule was derived for this
solver; OpenRadioss has no such option.

Which interface: TYPE25 for self-contact of folding thin walls (it handles
edges and nodes that pass a mid-surface); TYPE7 for an impactor or a
secondary node set against a surface, and to reproduce decks written with
it; TYPE24 for decks that use it; TYPE11 when beams or free shell edges hit
each other. A rigid wall replaces any of them where the obstacle is a plane,
cylinder or sphere. The penalty stiffness of a node may shorten the
increment through the contact time step; the stiffness scale factor of the
card is the first thing to check when it does.

The contact time step of a pair, `2/\omega` with `\omega^2 = k (1/m_s +
1/m_m)`, and the contact damping take the masses of the two sides from
:func:`~crashproof.explicit.rigid.contact_masses`: the nodal masses, except
at the massless nodes of a rigid body (all its mass on the master: the Abaqus
``*RIGID BODY`` with a ``*MASS`` on the reference node, an OpenRadioss
``/RBODY`` with massless secondary nodes or the mass on the card), which
would give a zero step. Such a node gets a share of the body,
`\min(M/n, (1/M + d^2/J_{min})^{-1})` (`n` nodes of the body, `d` the
distance of the node from its centre; the rotational term only while the
rotations are free), after the rule of the OpenRadioss nodal time step for
rigid bodies (the stiffness reported to the main node, checked with the mass
of the body). Rigid-body nodes that carry mass keep it, so those models are
unchanged; the compiled TYPE25 takes the same masses. The secondary nodes of
a :class:`~crashproof.explicit.tied.TiedType2` give their mass to the main
nodes and keep none; when they enter a contact (a skin tied to a solid, then
hit) they get the effective mass of the tie, `(\sum_j H_j^2/m_j)^{-1}` over
the nodes of their main segment (shape functions `H_j`), which is exact for
the lumped masses: the contact force at the node goes to the main nodes as
`H_j F`, and the node moves with `\sum_j H_j a_j`. A tied skin whose nodes
coincide with the block nodes then moves as the same skin merged onto the
block (``tests/test_contact_masses_tied.py``); before, the time step fell to
zero. The contact masses are formed on the device without synchronisation
(the rigid-body shares once, in the first, eager increment), so they also run
on CUDA and inside the CUDA graphs of the device-time mode
(``tests/test_contact_masses_cuda.py``).


Cohesive (tiebreak) contact between stacked shells
--------------------------------------------------

:class:`~crashproof.explicit.cohesive_contact.CohesiveContact` bonds the
nodes of a secondary surface to a main surface with the penalty
traction-separation law of the cohesive elements
(:class:`~crashproof.explicit.cohesive.BilinearTractionSeparation`), so that
a laminate modelled as one shell layer per ply group can delaminate without
matching meshes or a layer of cohesive elements. It corresponds to Abaqus
``*Cohesive Behavior`` with ``*Damage Initiation, criterion=QUADS`` and
``*Damage Evolution, type=ENERGY`` in general contact (node to surface), and
to the tiebreak contacts of other codes.

* Each secondary node is projected once, at time 0, on its closest main
  segment (the search of :class:`~crashproof.explicit.tied.TiedType2`); the
  bonded point keeps its parametric coordinates (small sliding).
* The initial offset `\boldsymbol\Delta_0` of the secondary node from its
  projection (the half thicknesses `(t_m + t_s)/2` of two shell layers
  modelled at their mid-surfaces) is split into two arms, `t_s/(t_m+t_s)`
  of it carried by the secondary layer and the rest by the main layer, so
  that both bonded points sit on the interface. The arms turn with their
  layers (``offset``):

  - ``'normals'`` (the default when the nodes have no rotational degrees of
    freedom): with the geometric normal of the segments around
    the node (Kirchhoff normal; forces in closed form). Bonds the Kirchhoff
    faces: under transverse shear the faces of Reissner-Mindlin layers slip by
    `(t_s\gamma_s + t_m\gamma_m)/2` without separation. In the impact
    demonstrator this exceeded the shear onset over the whole plate and the
    arms at the clamped edges tilted although the nodes are held; both
    interfaces were damaged everywhere
    (``verif/crash/cohesive_contact/shear_diag.py``).
  - ``'filtered'`` (the default, ``offset='auto'``, when all nodes of both
    surfaces have rotational degrees of freedom): with the nodal rotations of the
    shells without their
    hourglass part (per segment, Flanagan-Belytschko projector, exact for
    linear rotation fields), averaged over the segments around the node; the
    tractions apply moments. Carries bending, transverse shear and rigid
    rotations like the shell director, and is blind to the rotational
    hourglass pattern that the one-point shell restrains only by hourglass
    control. Nodes with prescribed rotations keep their own.
  - ``'rotations'``: with the nodal rotations themselves (the hourglass
    pattern let the layers of the single-leg bending strip separate through the
    arms: load lost).
  - ``'main'``: a rigid link along the main normal (spurious shear
    `(t/2)(\theta_m - \theta_s)` when the layers turn differently).

  An earlier option ``'averaged'`` (mean rotation of the segments) passed the
  strips but damaged the whole plate in the impact demonstrator; it was removed
  (2026-12) and its result files (``*_averaged*`` in
  ``verif/crash/cohesive_contact/results``) are historical.

  The separation `\boldsymbol\delta = \boldsymbol R (\boldsymbol x_s +
  \boldsymbol p_s - \sum_j H_j \boldsymbol x_j - \boldsymbol p_m)` is taken
  in the axes `\boldsymbol R` of the main segment, rebuilt every increment
  (large rotations); it is zero at time 0 (an initial gap or overlap is
  strain-free, like the strain-free adjustment of Abaqus).
* Tractions from the law with the tributary area of the secondary node;
  equal and opposite forces go to the main nodes with the shape functions,
  plus the forces of the rotation of the segment axes and of the normals or the
  moments of the rotations that carry the arms (exact gradient of the work:
  force and moment equilibrium of each pair). In compression the normal penalty acts undamaged and adds no
  damage. A pair is released at full damage and gives no force afterwards.
* The interface is an element block of the solver (``model.blocks``): the
  work of its tractions is in ``ALLIE`` and the dissipated part in
  ``ALLDMD``, as for :class:`~crashproof.explicit.cohesive.Cohesive8` (the
  normal work is split at `\delta_n = 0` when the opening changes sign, exact
  for the switch between the damaged and the undamaged normal stiffness). The
  penalty stiffness `k = A_s \max(E_N, E_S)` of a pair enters the element
  time step through a Gershgorin bound of the mass-scaled stiffness
  `\boldsymbol M^{-1/2}\boldsymbol K\boldsymbol M^{-1/2}`: with the Jacobian
  `\boldsymbol B` of the separation with respect to the nodes it depends on
  (``torch.func``), the row sum at a degree of
  freedom `a` is at most `\lambda_a = k\sum_c |B_{ca}| \sum_b |B_{cb}| /
  \sqrt{m_a m_b}` (masses and rotary inertias), and the pair step is `2 /
  \sqrt{\max\lambda}` over its nodes. For a node between two equal masses it
  is the exact `\sqrt{2m/k}`; on a bonded two-layer strip it is 0.7 of the
  exact critical step. The shells and the penalty contacts act on the same nodes with the
  same masses, so the pair step is `2/\sqrt{\lambda + \lambda_e}` with
  `\lambda_e` the largest element bound `(2/\Delta t_e)^2` of the shells at
  the node plus `2k_I/m_I` of the contacts (``combine_dt``): taking only the
  smaller of the separate steps was unstable on the 1.6 mm impact mesh. With ``dt_nodal`` the nodal time step `\sqrt{2 m_I /
  k_I}` uses `k_I = m_I \lambda_I / 2` (the penalty ties of OpenRadioss enter
  its nodal time step the same way). An earlier estimate that scaled `k` by
  `1 + |\boldsymbol\Delta|^2/l^2` for the lever of the offset was 20 % above
  the exact step on a fine DCB and unstable.

**With a penalty contact.** The layers sit at the contact distance of shell
contacts, so a contact between them would act in compression together with
the cohesive penalty. Pass the contact in ``contacts=``: it then skips the
pairs whose secondary entity has a bonded node of one side of the interface
and whose main entity has a bonded node of the other side, and takes over
when they are released. Contacts with other parts are unaffected. Not
available in the compiled TYPE25 (it falls back to torch when coupled).
A coupled TYPE7 starts the contact of a released node from its penetration
at release (release offset `p_c`, which afterwards only follows the
penetration down; the force acts on `p - p_c`). A pair is released where the
bonded geometry puts its node, which the offset arms can hold up to a tenth of
a millimetre inside the contact gap; without the offset the contact started
there with a finite force and gave back energy it never stored (impact
demonstrator, 1.6 mm mesh: 495 mJ, 5.5 % of the impact energy, by 1.6 ms).
While every pair is bonded the coupled contact changes nothing (bitwise).
Energy balances of such models must include ``ALLCT``.

**Automatic layer contact** (``layer_contact='auto'``, the default since
2026-12; ``layer_contact=False`` switches it off). When the model is built,
an interface between two shell layers (all nodes with rotational degrees of
freedom) with ``t_main`` and ``t_sec`` given and no ``contacts=`` gets this
coupled TYPE7 by itself: secondary nodes of ``secondary`` on the segments of
``main``, constant gap `(t_{main} + t_{sec})/2`, stiffness `E_c t_{main}`
with `E_c` the smallest transverse modulus of the main layer (``E2`` of its
plies, ``layer_modulus=`` to set it), no damping. It is in
``model.contacts`` and ``interface.auto_contact``. Without it released
layers pass through each other and an impactor that touches the top layer
only is no longer stopped once that layer gives way. Abaqus keeps contact
between cohesive surfaces after full damage in the same way. Impact
demonstrator with layer contact and all defaults: rebound, balance within
0.5 % (:doc:`explicit_verification`). Interfaces between solids, or without
the thicknesses, get no automatic contact.

**Points through the thickness of the layers.** Give every shell layer of a
stack at least two points through the thickness (``Ply(..., npt=2)``, with
``LayeredSection(..., rule='gauss')`` the exact elastic bending stiffness of
the ply; or ``npt=3`` with the midpoint rule). A layer of one ply with one
point (``npt=1``) has no bending stiffness: its nodal rotations are held only
by the transverse shear (mean rotation of each element) and the viscous
rotational hourglass control, while the offset arms of the interface turn
with them and load them with moments. In the impact demonstrator (1-point
outer plies) the hourglass energy reached 21 % of ``ALLIE`` at 2.6 ms and
34 % at 10 ms (1.6 mm mesh); on the 2.667 mm mesh (15 % at 2.6 ms) 68 % of it
was the viscous rotational hourglass of intact elements of the two outer
plies, and with two or three points per ply it fell to 3-4 %
(``verif/crash/hourglass``). The one-point layers also
miss the bending stresses at the ply surfaces: the ply damage changes with
the number of points. :class:`~crashproof.explicit.shell4.Shell4` warns at
setup when a section has no bending stiffness.

**Not done.** Large sliding of bonded pairs (the projection is fixed), rate
effects and a compiled path (the OpenRadioss rupture formulations of
``/INTER/TYPE2``, ``Spotflag`` 20-22, see *TYPE2 with rupture* above).


References
----------

- Simo, J. C. and Wong, K. K. (1991). Unconditionally stable algorithms for
  rigid body dynamics that exactly preserve energy and momentum.
  International Journal for Numerical Methods in Engineering, 31(1), 19-52.
  https://doi.org/10.1002/nme.1620310103
- Hallquist, J. O., Goudreau, G. L. and Benson, D. J. (1985). Sliding
  interfaces with contact-impact in large-scale Lagrangian computations.
  Computer Methods in Applied Mechanics and Engineering, 51(1-3), 107-137.
  https://doi.org/10.1016/0045-7825(85)90030-1
- Benson, D. J. and Hallquist, J. O. (1990). A single surface contact
  algorithm for the post-buckling analysis of shell structures. Computer
  Methods in Applied Mechanics and Engineering, 78(2), 141-163.
  https://doi.org/10.1016/0045-7825(90)90098-7
- Belytschko, T. and Neal, M. O. (1991). Contact-impact by the pinball
  algorithm with penalty and Lagrangian methods. International Journal for
  Numerical Methods in Engineering, 31(3), 547-572.
  https://doi.org/10.1002/nme.1620310309
