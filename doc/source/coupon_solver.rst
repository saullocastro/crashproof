The coupon solver
=================

:class:`crashproof.solver.Solver` integrates the equations of motion
:eq:`ov-motion` of a solid mesh of 8-node hexahedra with prescribed
displacements and no other loads. It was written for the compression of
coupons of 3D-printed composites made of continuous-fibre layers and nylon
walls, up to and beyond the peak load, as computed by Abaqus/Explicit with the
user material ``ccf3d``. The elements, the material frames, the bulk viscosity,
the mass scaling and the deletion of elements follow that model, so that the
force-displacement curves, the energies and the damage maps can be compared
increment by increment, see :doc:`verification`.

It shares no code path with the general solver, except the C++ core of the
``ccf3d`` material (``csrc/ccf3d.cuh``). Use it for C3D8 meshes that must
follow Abaqus closely; use the general solver for shells, contact, loads and
everything else (:doc:`overview`).

The internal forces are integrated on the current configuration, and the
stresses are updated from strain increments in a frame that rotates with the
material. All arrays are in double precision. The units are those of the deck;
the coupon decks use N, mm, s, MPa and t/mm\ :sup:`3`.


Workflow
--------

An analysis has four stages.

1. **Deck.** :class:`.AbaqusDeck` reads the subset of the Abaqus keyword
   language used by the coupon decks: nodes, C3D8 elements, sets, surfaces,
   orientations, sections, materials, kinematic couplings, the smooth-step
   amplitude, the boundary conditions, ``*Fixed Mass Scaling`` and
   ``*Bulk Viscosity``.

2. **Model.** :func:`.model_from_deck` turns the deck into a
   :class:`.Model`: node coordinates, zero-based connectivity, one material
   object per section material (:func:`.make_material`), the orientation of
   each element, the prescribed degrees of freedom with their values at
   amplitude 1, the node groups whose reactions are summed in the history,
   the step time, the amplitude time, the bulk viscosity parameters and the
   mass-scaling target. The kinematic couplings of the grips are reduced to
   prescribed displacements of the surface nodes, see
   :doc:`boundary_conditions`. A :class:`.Model` can also be built directly
   from arrays, e.g. for single-element tests. Element mass-scaling factors
   exported from Abaqus can be passed as ``ms_factor``, see
   :doc:`explicit_mass_scaling`.

3. **Solver.** :class:`crashproof.solver.Solver` copies the model to the
   device (``'cpu'`` or ``'cuda'``), assembles the lumped and scaled mass,
   computes the wave speeds and the stable increment, and groups the elements
   by material. :meth:`crashproof.solver.Solver.step` advances one increment.
   :class:`.FusedSolver` takes the same model and the same set-up, and
   advances ``n`` increments per call with a compiled routine,
   :meth:`.FusedSolver.advance` and :meth:`.FusedSolver.advance_to`.
   Several models can be concatenated into one with :func:`.concat_models`
   and solved together, see :doc:`batching`.

4. **Outputs.** :meth:`crashproof.solver.Solver.history` returns the time,
   the increment, the summed reactions ``RF_<group>`` and mean displacements
   ``U_<group>`` of each node group and the energies ``ALLWK``, ``ALLIE``,
   ``ALLPD``, ``ALLDMD``, ``ALLVD``, ``ALLKE`` and ``ALLSE``, see :doc:`energies`. The
   state is available on the solver: displacements ``u``, velocities ``v``,
   stresses ``stress`` in the material frame of each integration point,
   state variables per material group, integrated corotational strains
   ``le``, and the flags of active points and elements. The script
   ``verif/run_coupon.py`` writes the force-displacement history and element
   fields of coupon runs in the format used by the project.

A minimal run reads::

    from crashproof.build import model_from_deck
    from crashproof.fused import FusedSolver
    from crashproof.materials.ccf3d_mat import CCF3D

    model = model_from_deck('coupon.inp', user_factory=lambda md: CCF3D(md))
    solver = FusedSolver(model, device='cuda')
    while solver.t < solver.T:
        solver.advance_to(solver.t + solver.T / 100)
        print(solver.history())


Chapters
--------

The chapters follow the order of one increment. The time integration is in
:doc:`explicit_integration`, the energies in :doc:`energies`, and the two
implementations in :doc:`implementation`.

.. toctree::
    :maxdepth: 1

    c3d8_element
    kinematics_frames
    bulk_viscosity
    boundary_conditions
    materials
    element_deletion
    batching
