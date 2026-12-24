CrashProof: explicit finite element solver for crash and crush, on GPU and CPU
==============================================================================

The ``crashproof`` package integrates the motion of finite element models in
time with central differences, in double precision, on the CPU or on NVIDIA
GPUs. It is written for impact, crash and crush: thin walls that fold, solids
that yield and break, laminates that delaminate, and the contact between them.

It has two solvers:

* the **general explicit solver**, :class:`~crashproof.explicit.solver.CrashSolver`
  in ``crashproof.explicit``: shells, solid-shells, solids, cohesive
  elements, beams, trusses and springs; metals, elastomers, foams and
  composites with failure; rigid bodies, constraints, rigid walls and penalty contact. It
  reads OpenRadioss and Abaqus/Explicit decks;

* the **coupon solver**, :class:`crashproof.solver.Solver` and
  :class:`.FusedSolver`: meshes of fully integrated C3D8 hexahedra with the
  ``ccf3d`` damage model, which reproduces an Abaqus/Explicit model of
  compression coupons of 3D-printed continuous-fibre composites, see
  :doc:`coupon_solver`.

Each has a vectorised torch implementation, which is the reference, and a
compiled one in C++ and CUDA that agrees with it to round-off, see
:doc:`implementation`.

Start with :doc:`overview` for the steps of an analysis, and with
:doc:`features` for what is available and where it was verified.


User guide
----------

.. toctree::
    :maxdepth: 1

    overview.rst
    features.rst
    installation.rst
    conventions.rst
    element_choice.rst
    documentation_levels.rst
    repository_structure.rst


Theory
------

The chapters follow one increment: the time integration, the elements, the
materials and their failure, then the constraints and the contact.

.. toctree::
    :maxdepth: 2

    explicit_integration.rst
    explicit_mass_scaling.rst
    energies.rst
    explicit_elements.rst
    explicit_materials.rst
    explicit_constraints_contact.rst
    coupon_solver.rst


Analyses and solvers
--------------------

.. toctree::
    :maxdepth: 1

    explicit_radioss_decks.rst
    explicit_abaqus_decks.rst
    explicit_initial_state.rst
    explicit_output_control.rst
    explicit_agent_output.rst
    implementation.rst
    compiled_blocks.rst
    explicit_distributed.rst
    gpu_notes.rst


Verification
------------

.. toctree::
    :maxdepth: 1

    explicit_verification.rst
    verification.rst
    performance.rst


Worked examples
---------------

.. toctree::
    :maxdepth: 1

    notebooks/getting_started.nblink
    notebooks/single_element_abaqus.nblink

..  When worked_examples.rst (table and toctree of the notebooks ex_* and
    tut_* of the general solver) is merged, add it above as the first entry.


crashproof API
--------------

.. toctree::
    :maxdepth: 2

    api.rst


License
-------

.. literalinclude:: ../../LICENSE


Indices and tables
------------------

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
