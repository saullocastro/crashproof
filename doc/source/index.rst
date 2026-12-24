CrashProof: explicit finite element solver for crash and crush, on GPU and CPU
==============================================================================

This package is an explicit finite element solver for solid models meshed
with 8-node hexahedra, written in double precision for the CPU and for CUDA
GPUs. It reproduces the Abaqus/Explicit model of compression coupons of
3D-printed continuous-fibre composites: C3D8 elements with mean dilatation,
lumped mass with fixed mass scaling, central differences, bulk viscosity,
grips through kinematic couplings, the ``ccf3d`` damage model of the fibre
layers as a user material, an elastic - perfectly plastic nylon and element
deletion. The Python package is imported as ``crashproof``.

With it you can:

* read an Abaqus/Explicit deck of the coupon type into a :class:`.Model`
  with :func:`.model_from_deck`, see :doc:`overview`;

* advance the model in time with the vectorised torch reference,
  :class:`crashproof.solver.Solver`, or with the fused C++/CUDA increment,
  :class:`.FusedSolver`, which gives the same result to round-off and runs
  many increments per call, see :doc:`implementation`;

* run several coupons at once as one system of disjoint meshes,
  :func:`.concat_models`, see :doc:`batching`;

* compare the reaction forces, energies and damage fields with the
  Abaqus/Explicit reference, see :doc:`verification`.

The package also holds a general explicit solver for thin-walled structures
under impact and crush, ``crashproof.explicit``: one-point, fully
integrated and triangular shells, solid-shells, hexahedra, cohesive
elements, beams and springs; plasticity with failure, anisotropic, layered
composite and foam materials; rigid bodies, kinematic constraints, rigid
walls and penalty contact; conventional and selective mass scaling; and the
controls and output of a crash analysis. It reads OpenRadioss decks and is
verified against OpenRadioss and Abaqus/Explicit, see
:doc:`explicit_overview`.


User guide
----------

.. toctree::
    :maxdepth: 1

    overview.rst
    documentation_levels.rst
    repository_structure.rst


Theory
------

.. toctree::
    :maxdepth: 1

    explicit_integration.rst
    c3d8_element.rst
    kinematics_frames.rst
    bulk_viscosity.rst
    boundary_conditions.rst
    materials.rst
    element_deletion.rst
    energies.rst
    batching.rst


Implementation
--------------

.. toctree::
    :maxdepth: 1

    implementation.rst
    gpu_notes.rst


Verification
------------

.. toctree::
    :maxdepth: 1

    verification.rst
    performance.rst


General explicit solver
-----------------------

.. toctree::
    :maxdepth: 1

    explicit_overview.rst
    explicit_elements.rst
    explicit_qeph_drilling.rst
    explicit_materials.rst
    explicit_constraints_contact.rst
    explicit_mass_scaling.rst
    explicit_initial_state.rst
    explicit_output_control.rst
    explicit_agent_output.rst
    explicit_distributed.rst
    explicit_radioss_decks.rst
    explicit_abaqus_decks.rst
    explicit_verification.rst


Worked examples
---------------

.. toctree::
    :maxdepth: 1

    notebooks/getting_started.nblink
    notebooks/single_element_abaqus.nblink


API reference
-------------

.. toctree::
    :maxdepth: 2

    api.rst


Indices and tables
------------------

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
