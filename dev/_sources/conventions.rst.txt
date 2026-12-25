Conventions
===========

Units
-----

The solvers have no unit system. Every quantity is in the units of the model,
which must be consistent: one unit each of mass, length and time, from which
force, stress and energy follow. The systems used in the decks of the
verification are

.. list-table::
    :header-rows: 1

    * - Mass
      - Length
      - Time
      - Force
      - Stress
      - Energy
      - Used by
    * - t
      - mm
      - s
      - N
      - MPa
      - mJ
      - Abaqus decks, coupons
    * - kg
      - mm
      - ms
      - kN
      - GPa
      - J
      - OpenRadioss decks
    * - g
      - mm
      - ms
      - N
      - MPa
      - mJ
      - OpenRadioss decks

Densities follow from the first two, e.g. steel is `7.8 \times 10^{-9}`
t/mm\ :sup:`3` or `7.8 \times 10^{-6}` kg/mm\ :sup:`3`. The run folder states
the unit of each quantity when the system is known
(:mod:`crashproof.results.units`).


Nodes and degrees of freedom
----------------------------

Node indices in the model are zero-based rows of ``X0``; the identifiers of a
deck are kept beside them. A node has three translations and, where ``rot`` is
true, three rotations, numbered

.. math::
    0, 1, 2 = u_x, u_y, u_z, \qquad 3, 4, 5 = \theta_x, \theta_y, \theta_z

in the global axes. This numbering is that of ``dofs`` in
:class:`~crashproof.explicit.model.Prescribed` and of ``dof`` in
:class:`~crashproof.explicit.model.Load`. The rotations are integrated as
angular velocities ``w`` in global axes. ``th``, their time integral, is a
rotation vector only while the rotations are small, and the elements do not
use it.

Displacements ``u`` and accelerations ``a`` belong to the time `t^n`, the
velocities ``v`` and ``w`` to the half step `t^{n-1/2}`.


Frames
------

* **Global axes**: coordinates, displacements, velocities, nodal forces and
  moments, reactions.
* **Element frame**: the stresses of the shells and of the corotational
  solids are stored in a frame that turns with the element, so a rigid
  rotation leaves them unchanged. The normal of a shell follows the
  right-hand rule on its connectivity, and the points through the thickness
  run from the bottom to the top along it.
* **Ply frame**: the angle of a ply turns the first axis of the ply about the
  element normal, positive counter-clockwise, see :doc:`composites`.
* **Jaumann update**: with this option of the solids the stresses are in
  global axes.

The coupon solver stores its stresses in the material frame of each
integration point, see :doc:`kinematics_frames`.


Stress and strain components
----------------------------

.. list-table::
    :header-rows: 1
    :widths: 34 30 36

    * - Where
      - Order
      - Shear strain
    * - shell points (:mod:`crashproof.explicit.plane_stress`)
      - 11, 22, 12
      - engineering, `\gamma_{12} = 2\varepsilon_{12}`
    * - solid points (:mod:`crashproof.explicit.solid_materials`)
      - 11, 22, 33, 12, 23, 13
      - engineering, `\gamma_{ij} = 2\varepsilon_{ij}`
    * - coupon solver (:mod:`crashproof.solver`)
      - 11, 22, 33, 12, 23, 31
      - **tensor**, `\varepsilon_{ij}`, as in an Abaqus VUMAT

The last two orders are the same; the shear strains differ by the factor 2.


Signs
-----

* Stresses and strains are positive in tension, and the pressure is positive
  in compression.
* The stress triaxiality is `\eta = \sigma_m / \bar\sigma`, positive in
  tension.
* The net force on a node is `\boldsymbol f_{ext} + \boldsymbol f_{cont} -
  \boldsymbol f_{int}`: ``fint`` is the force that the node exerts on the
  elements.
* A reaction is the force that the support exerts on the node.
* A penetration is positive when the surfaces overlap. The gap of a hand-over
  file is negative then, as the Abaqus ``COPEN``.


Energies
--------

The energies have the names of Abaqus/Explicit, ``ALLWK``, ``ALLIE``,
``ALLKE`` and so on, in both solvers. :doc:`energies` defines them and gives
the differences from the OpenRadioss bookkeeping.
