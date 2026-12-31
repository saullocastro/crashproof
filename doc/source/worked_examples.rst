.. _worked-examples:

Worked examples
===============

These notebooks are complete analyses, stored with their outputs, each compared
with a reference: a closed form, a published result, or a run of OpenRadioss or
Abaqus/Explicit. They are level 4 of the documentation
(:doc:`documentation_levels`). The files are in ``notebooks/`` at the root of
the repository, with their input files and stored references in
``notebooks/data``. Names that start with ``ex_`` are short examples of one
feature; ``tut_`` are longer tutorials.

.. list-table:: General explicit solver
    :header-rows: 1
    :widths: 32 38 30

    * - Notebook
      - Shows
      - Reference
    * - :doc:`notebooks/ex_single_hex_tension`
      - a model built in Python: one Hex8R element, Johnson-Cook plasticity,
        unloading, strain rate
      - closed form of uniaxial tension
    * - :doc:`notebooks/ex_taylor_bar`
      - impact of a copper cylinder on a rigid wall, adiabatic heating, mesh
        dependence
      - Johnson and Cook (1983), computed and measured shapes
    * - :doc:`notebooks/ex_cantilever_shell_dynamic`
      - Shell4, ShellQEPH and Shell4FI under a suddenly applied load
      - beam theory: deflection, period, tip history
    * - :doc:`notebooks/ex_radioss_deck_tube_crush`
      - reading an OpenRadioss deck; the run folder in JSON and HDF5, for
        agents and scripts
      - OpenRadioss on the same deck
    * - :doc:`notebooks/ex_s4_given_motion`
      - one S4 shell on given motions of its nodes, two kinematics of Shell4FI
      - Abaqus/Explicit on the same motions
    * - :doc:`notebooks/ex_abaqus_deck`
      - reading an Abaqus/Explicit deck; rigid cap on a steel plate
      - Abaqus/Explicit on the same deck
    * - :doc:`notebooks/ex_design_checks`
      - lowest modes, quasi-static verdict and reserve factors of a composite panel
      - lamination theory
    * - :doc:`notebooks/ex_sandwich_fasteners`
      - a bolted sandwich panel: frequencies with fasteners, core shear and delamination
      - sandwich beam with shear deformation; equilibrium by hand
    * - :doc:`notebooks/tut_composite_coupon_failure`
      - layered shells with progressive ply damage, Hashin and Puck, damage
        maps
      - classical lamination theory: first-ply and fibre failure
    * - :doc:`notebooks/tut_cohesive_dcb`
      - cohesive elements in a double cantilever beam
      - linear elastic fracture mechanics; beam on elastic foundation
    * - :doc:`notebooks/tut_contact_and_ties`
      - TYPE7, TYPE24 and a rigid spherical wall; a tied doubler
      - mass on the spring of a clamped plate; energy balance
    * - :doc:`notebooks/tut_gpu_and_compiled`
      - switching between torch, compiled CPU and CUDA; timings
      - the torch reference
    * - :doc:`notebooks/tut_design_study`
      - a design study of a square aluminium tube: twelve designs, effects,
        response surface, Pareto front
      - mean crush force of Wierzbicki and Abramowicz (1983)

.. list-table:: Coupon solver
    :header-rows: 1
    :widths: 32 38 30

    * - Notebook
      - Shows
      - Reference
    * - :doc:`notebooks/getting_started`
      - a nylon block in compression, torch and fused solver
      - the torch solver
    * - :doc:`notebooks/single_element_abaqus`
      - single elements with the ``ccf3d`` damage model and nylon
      - Abaqus/Explicit

Every notebook states its run time. To run one again, start Jupyter in
``notebooks/``, or execute it in place::

    cd notebooks
    jupyter nbconvert --to notebook --execute --inplace ex_single_hex_tension.ipynb

The compiled kernels are built on the first use, which takes a few minutes;
``python -m crashproof.ext_build --all`` builds them beforehand. The tube
example needs a deck that is not in the repository, see its first section.

.. toctree::
    :hidden:

    notebooks/ex_single_hex_tension
    notebooks/ex_taylor_bar
    notebooks/ex_cantilever_shell_dynamic
    notebooks/ex_s4_given_motion
    notebooks/ex_radioss_deck_tube_crush
    notebooks/ex_abaqus_deck
    notebooks/ex_design_checks
    notebooks/ex_sandwich_fasteners
    notebooks/tut_composite_coupon_failure
    notebooks/tut_cohesive_dcb
    notebooks/tut_contact_and_ties
    notebooks/tut_gpu_and_compiled
    notebooks/tut_design_study
