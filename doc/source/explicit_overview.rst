General explicit solver
=======================

Besides the coupon solver of the previous chapters, the package holds a
general explicit solver for thin-walled structures under impact and crush:
shells, solids, beams, trusses, springs and cohesive elements with six or three
degrees of freedom per node, rigid bodies and kinematic constraints, penalty
contact, rigid walls, selective mass scaling and the controls of a crash
analysis. It lives in ``crashproof.explicit`` and does not share code
paths with the coupon solver :class:`crashproof.solver.Solver`, which stays
unchanged; both use the same central-difference scheme
(:doc:`explicit_integration`) in double precision on the CPU or a CUDA GPU.

The element formulations, contact algorithms and keyword conventions are
those of OpenRadioss, so that a deck of that code can be read and its time
histories compared one to one (:doc:`explicit_radioss_decks`,
:doc:`explicit_verification`). They were implemented from the published
papers and the Radioss Theory Manual and Reference Guide; the OpenRadioss
source code was read only to confirm conventions (signs, defaults, the
meaning of a flag), never translated. Where a formulation exists only in
that source, it is not reproduced, see :ref:`explicit-not-supported`.

The present implementation is vectorised torch: every element block, contact
and constraint is a set of tensor operations over all its members, written so
that a compiled kernel with one thread per element can replace it later, as
the fused increment replaced the torch increment of the coupon solver
(:doc:`implementation`).


The model
---------

A :class:`~crashproof.explicit.model.CrashModel` is a plain container:

* the nodes: initial coordinates ``X0`` and the mask ``rot`` of the nodes
  that carry rotations (shell, beam and spring nodes);
* the element blocks ``blocks``: one object per group of elements of the
  same formulation and material (:doc:`explicit_elements`);
* the kinematic objects ``rigid`` (rigid bodies, RBE2/RBE3 elements, tied
  interfaces) and ``walls`` (rigid walls, nodal damping), the contact
  interfaces ``contacts`` (:doc:`explicit_constraints_contact`);
* the prescribed motions (:class:`~crashproof.explicit.model.Prescribed`:
  fixed, velocity or displacement of chosen degrees of freedom with an
  :class:`~crashproof.explicit.model.Amplitude`), the concentrated and follower
  loads ``loads`` (:class:`~crashproof.explicit.model.Load`,
  :class:`~crashproof.explicit.pressure.Pressure`), the initial velocities
  ``v0``, ``w0`` and the added nodal masses ``added_mass``;
* the selective mass scaling ``ams`` and the conventional mass-scaling target
  ``dt_min_target`` (:doc:`explicit_mass_scaling`);
* the monitors ``monitors``: sensors, stop criteria, section forces and
  output writers, called after every increment
  (:doc:`explicit_output_control`);
* the step duration ``T`` and the safety factor ``dt_factor`` on the
  stable increment (0.9, the OpenRadioss default).

One model can also run in several processes with one device each
(:doc:`explicit_distributed`), for now without contact and ties.

A model is built by hand from arrays (the tests do this) or from an
OpenRadioss deck by :func:`~crashproof.explicit.from_radioss.model_from_radioss`.
Units are those of the input; the OpenRadioss decks of the verification use
mm, ms, kg and kN or mm, s, t and N.

The solver :class:`~crashproof.explicit.solver.CrashSolver` moves the model to
a device, calls the ``setup`` of every object, assembles the lumped masses
and rotary inertias and computes the initial accelerations. Its state is a
set of nodal tensors: displacements ``u`` at time `t^n`, half-step
velocities ``v`` and angular velocities ``w`` (global axes) at
`t^{n-1/2}`, accelerations ``a`` and ``wdot``, and the internal, contact and
external forces and moments.


One increment
-------------

:meth:`~crashproof.explicit.solver.CrashSolver.step` advances the solution by
one increment `\Delta t^n`. The objects of the model enter at fixed places,
always in the same order, so that every feature is a hook and the loop
itself does not change when a feature is added:

1. **Velocities.** `v^{n+1/2} = v^{n-1/2} + \tfrac12(\Delta t^n +
   \Delta t^{n-1}) a^n`, and the same for the angular velocities at the
   nodes with rotations.
2. **Prescribed motions** overwrite the half-step velocities of their
   degrees of freedom; the work of the overwrite (the impulse of a jump in a
   prescribed velocity) is added to the external work.
3. **Walls** (``model.walls``: rigid walls and damping) act on the
   half-step velocities of their secondary nodes, before the rigid bodies,
   as in OpenRadioss.
4. **Rigid bodies and constraints** (``model.rigid``) set the velocities of
   their dependent nodes from their master.
5. **Displacements** `u^{n+1} = u^n + \Delta t^n v^{n+1/2}`.
6. **Forces at** `t^{n+1}`: external loads (concentrated loads with their
   amplitude, follower loads on the current geometry), then the internal
   forces and moments of every element block (``block.forces``), then the
   contact forces (``contact.forces``).
7. **Accelerations** from the net force `f_{ext} + f_{cont} - f_{int}`:
   division by the lumped mass and rotary inertia, or the solution of the
   scaled mass system of selective mass scaling (``model.ams``).
8. **Walls and rigid bodies again**: the walls collect their reactions, the
   rigid bodies and constraints sum the forces of their nodes and integrate
   their master; the prescribed accelerations overwrite theirs.
9. **Reactions** at the prescribed degrees of freedom,
   `r = m a - f` (with selective mass scaling `\hat M a - f`).
10. **Energies** (below), then the **monitors** (``after_step``); a monitor
    with ``stop`` set ends :meth:`~crashproof.explicit.solver.CrashSolver.run`.

The start differs from a plain increment in one point: the initial
accelerations come from the loads at `t = 0` and from the internal forces of
a cycle with a zero increment, in which the strain increments vanish and
only the viscous forces of the initial velocities remain (hourglass and
membrane damping, bulk viscosity), as the cycle 0 of OpenRadioss. The first
half step is `v^{1/2} = v^0 + \tfrac12 \Delta t\, a^0`, with `a^0` from the
equations of motion of the constrained model (Radioss Theory Manual, "Numerical
Starting Procedure"): the forces of `t = 0` on the nodes of rigid bodies and RBE2, on
tied nodes and on RBE3 reference nodes act on the nodes that carry them.


The time increment
------------------

:meth:`~crashproof.explicit.solver.CrashSolver.next_dt` recomputes the
increment before every step, as OpenRadioss does: ``dt_factor`` times the
smallest of the element time steps and the contact time steps. The element
time step of a shell is its characteristic length over the plane-stress
wave speed, evaluated on the current geometry for the blocks that provide
``stable_dt_current``; the contact time step limits the increment where the
penalty stiffness of a node exceeds what its mass can carry. Three things
change this:

* conventional mass scaling to a target (``dt_min_target``) fixes the
  increment and adds mass to the elements that would need a smaller one;
* selective mass scaling sets the increment itself
  (``model.ams.next_dt``), by default without the contact time steps, as
  OpenRadioss under ``/DT/AMS``;
* objects of ``model.walls`` with a ``limit_dt`` method may shorten it last
  (Rayleigh damping shortens the increment as OpenRadioss does).

The increment is also shortened to end exactly at ``model.T``.
:doc:`explicit_mass_scaling` explains when to use which mass scaling.


Energies
--------

The solver keeps the global energies in
``solver.E`` (:class:`~crashproof.explicit.solver.CrashSolver`), with the names of the
coupon solver (:doc:`energies`):

* ``ALLWK``, the external work: the loads, the reactions of the prescribed
  degrees of freedom (trapezoidal rule on force times displacement
  increment), the work of the velocity overwrites, and the work of the
  rigid walls and of the damping objects, which OpenRadioss also books as
  external work;
* ``ALLIE``, the internal energy of all blocks, including the hourglass
  energy and the bulk-viscosity work;
* ``ALLHG``, the hourglass energy alone;
* ``ALLKE``, the kinetic energy of the nodes and the rigid bodies, with the
  full-step velocity `v^{n+1} = v^{n+1/2} + \tfrac12 \Delta t\, a^{n+1}`
  evaluated at the same time as the internal energy, which makes the
  balance second-order in the increment; with selective mass scaling it
  includes the kinetic energy of the added mass;
* ``ALLCT``, the contact energy: the work of the contact forces with the
  sign reversed (penalty, damping and friction together); the interfaces
  also keep the friction dissipation and the damping work separately.

For a conservative model `ALLKE + ALLIE + ALLCT - ALLWK` stays at its
initial value; its drift is the usual first check of a run. Three
OpenRadioss conventions matter when the energies are compared with its
output: OpenRadioss books the hourglass energy outside its internal energy,
the damping of a TYPE7 interface outside its contact energy, and the
friction energy as the total friction work. The time-history writer of the
verification (``verif/crash/run_rad.py``) converts accordingly.


Devices and precision
---------------------

All tensors are float64. A model runs on the CPU or, with
``CrashSolver(model, device='cuda')``, on a GPU; the results agree to
round-off. The compiled shells, contact and rigid bodies, the torch contact
forces, the nodal time step and the pressure loads sum without floating-point
atomics (sorts and segmented sums, or gathers). The scatter additions of the
torch element blocks and of the nodal masses use ``index_add_``, which on a
GPU adds with atomics: on the CPU a run is reproducible bit for bit, on a
GPU two identical runs differ in the last bits of the nodal masses already,
and in a crash run (damage, deletion, contact) the difference grows (on the
composite tube, about 10 % in absorbed energy and deleted shells).
:func:`~crashproof.explicit.determinism.set_deterministic` (or
``FEX_DETERMINISTIC=1``; off by default) replaces these sums on CUDA tensors
by sorted segmented sums; it changes nothing on the CPU. It stays off by
default because of its cost with torch blocks on CUDA (A100 MIG 1g.10gb,
``verif/crash/layer_contact/det_cost.py``): torch Shell4 plates with Type7
contact +12 % (3,200 shells) and +5 % (9,800), with a cohesive contact +28 %
and +36 % per increment; torch composite tube +1.4 %, compiled tube 0 %.
The cohesive contact, tied interface and mass scaling are covered. The restart files
are exact on a given device (:doc:`explicit_output_control`).

The vectorised torch code is the reference implementation. On a crash-tube
model of 30,744 shells with self-contact it runs at about 240 ms per
increment on a seventh of an A100 GPU; compiled kernels of the blocks, the
contact and the mass scaling, written as the fused increment of the coupon
solver, are the next step.


Chapters
--------

* :doc:`explicit_elements`: the element blocks and when to use which;
* :doc:`explicit_materials`: the point materials and failure models;
* :doc:`explicit_constraints_contact`: rigid bodies, constraints, rigid
  walls and contact;
* :doc:`explicit_mass_scaling`: conventional and selective mass scaling;
* :doc:`explicit_initial_state`: initial stresses, thicknesses and
  geometric imperfections;
* :doc:`explicit_output_control`: sections, sensors, damping, restart and
  VTK output;
* :doc:`explicit_radioss_decks`: building a model from an OpenRadioss deck;
* :doc:`explicit_verification`: the agreement with OpenRadioss, Abaqus and
  closed-form solutions.
