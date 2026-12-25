Constraints, rigid walls and contact
====================================

Three kinds of objects act on the nodes besides the elements:

* kinematic constraints, which replace the motion of some nodes by that of
  others (``model.rigid``): rigid bodies, RBE2 and RBE3 elements, tied
  interfaces;
* rigid walls, which act on the velocities of the nodes that reach them
  (``model.walls``);
* penalty contacts, which add forces (``model.contacts``).

Joints, springs and mesh-independent fasteners connect nodes or surfaces with
a stiffness; joints and springs are element blocks
(:doc:`beams_springs`). The place of each kind in the increment is given in
:doc:`explicit_integration`.

.. toctree::
    :maxdepth: 1

    constraints
    fasteners
    contact
