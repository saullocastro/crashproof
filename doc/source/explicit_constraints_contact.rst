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
meshes and models spot welds. The penalty and rupture formulations of TYPE2
are not implemented.

These objects use the interface of the rigid bodies, so they need no change
of the solver; a node may belong to only one of them (the OpenRadioss
hierarchy of constraints is not reproduced and is reported as an error), and
the RBE elements are not combined with selective mass scaling. Joints
between rigid bodies are element blocks
(:class:`~crashproof.explicit.joints.KJoint2`, :doc:`explicit_elements`).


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
  (:ref:`explicit-conventions`).
* :class:`~crashproof.explicit.contact.Type25` (``/INTER/TYPE25``): symmetric
  node-to-surface contact between two surfaces or self-contact of one, with
  a linear penalty, optional edge-to-edge contact, a side memory per node
  (a node that crossed a shell mid-surface in one increment is pushed back,
  not through) and a stiffness blend after a sudden deep penetration, so
  that such an event creates no energy. The automatic self-contact of a
  crush analysis.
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

Which interface: TYPE25 for self-contact of folding thin walls (it handles
edges and nodes that pass a mid-surface); TYPE7 for an impactor or a
secondary node set against a surface, and to reproduce decks written with
it; TYPE24 for decks that use it; TYPE11 when beams or free shell edges hit
each other. A rigid wall replaces any of them where the obstacle is a plane,
cylinder or sphere. The penalty stiffness of a node may shorten the
increment through the contact time step; the stiffness scale factor of the
card is the first thing to check when it does.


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
