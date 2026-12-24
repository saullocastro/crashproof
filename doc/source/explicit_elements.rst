Elements of the general solver
==============================

Every element type is an *element block*: one object that holds the
connectivity, the section data, the material and the state of a group of
elements, and that implements the interface the solver calls:

* ``setup(solver)``, once, when the solver is created;
* ``masses()``, the lumped mass and rotary inertia;
* ``stable_dt()`` and, where the time step follows the geometry,
  ``stable_dt_current(solver)``;
* ``forces(solver, dt)``, which updates the state from the half-step
  velocities and adds the nodal forces and moments.

A block keeps the cumulative energies ``eint`` (internal, including
hourglass) and ``ehg`` (hourglass) per element. Eroded elements are flagged
in ``active``; they give no force and their state is frozen.

:doc:`element_choice` compares the blocks in one table and says when to use
which. The chapters below place the formulations side by side; the equations,
with their sources, are in the Notes of each class. The C3D8 element of the
coupon solver is another code path, see :doc:`c3d8_element`.

.. toctree::
    :maxdepth: 1

    shells
    explicit_qeph_drilling
    solids
    cohesive_zone
    beams_springs
