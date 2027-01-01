API reference
=============

The package has no top-level imports: each module is imported by its full
name, e.g. ``from crashproof.explicit.solver import CrashSolver`` or
``from crashproof.solver import Model, Solver``. The pages below render the
docstrings of the modules (levels 1 and 2, see :doc:`documentation_levels`).
The compiled code in ``csrc/`` has no Python API of its own; it is reached
through the ``fused`` modules and described in :doc:`implementation` and
:doc:`compiled_blocks`.


General explicit solver
-----------------------

Model, increment and time step
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autosummary::
    :toctree: _autosummary

    crashproof.explicit.model
    crashproof.explicit.solver
    crashproof.explicit.device_loads
    crashproof.explicit.nodal_dt
    crashproof.explicit.short_increment
    crashproof.explicit.finite
    crashproof.explicit.joint_sum
    crashproof.explicit.ams
    crashproof.explicit.admas
    crashproof.explicit.determinism
    crashproof.explicit.distributed

Elements
~~~~~~~~

.. autosummary::
    :toctree: _autosummary

    crashproof.explicit.shell4
    crashproof.explicit.shell3
    crashproof.explicit.shell4fi
    crashproof.explicit.tshell
    crashproof.explicit.hex8r
    crashproof.explicit.tetpenta
    crashproof.explicit.cohesive
    crashproof.explicit.beam
    crashproof.explicit.beam_sections
    crashproof.explicit.fibre_beam
    crashproof.explicit.quadratic_beam
    crashproof.explicit.truss
    crashproof.explicit.abaqus_beams
    crashproof.explicit.spring
    crashproof.explicit.joints

Materials and failure
~~~~~~~~~~~~~~~~~~~~~

.. autosummary::
    :toctree: _autosummary

    crashproof.explicit.plane_stress
    crashproof.explicit.solid_materials
    crashproof.explicit.tabulated
    crashproof.explicit.anisotropic
    crashproof.explicit.hyperelastic
    crashproof.explicit.foam
    crashproof.explicit.composite
    crashproof.explicit.ply_damage
    crashproof.explicit.failure
    crashproof.explicit.ductile

Constraints, walls, loads and contact
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autosummary::
    :toctree: _autosummary

    crashproof.explicit.rigid
    crashproof.explicit.rbe
    crashproof.explicit.tied
    crashproof.explicit.tied_rupture
    crashproof.explicit.tie_groups
    crashproof.explicit.fastener
    crashproof.explicit.connector
    crashproof.explicit.pretension
    crashproof.explicit.rwall
    crashproof.explicit.rwall_shapes
    crashproof.explicit.contact
    crashproof.explicit.contact_extra
    crashproof.explicit.cohesive_contact
    crashproof.explicit.pressure
    crashproof.explicit.damping

Compiled code
~~~~~~~~~~~~~

.. autosummary::
    :toctree: _autosummary

    crashproof.explicit.fused_shell
    crashproof.explicit.fused_solid
    crashproof.explicit.fused_line
    crashproof.explicit.fused_joint
    crashproof.explicit.fused_contact
    crashproof.explicit.contact_audit
    crashproof.explicit.increment_penalty
    crashproof.explicit.border_points
    crashproof.explicit.edge_contact
    crashproof.explicit.fused_edge
    crashproof.explicit.near_contact
    crashproof.explicit.deletion
    crashproof.explicit.fused_rigid
    crashproof.explicit.fused_step
    crashproof.explicit.fused_tied
    crashproof.explicit.fused_rbe2
    crashproof.explicit.fused_rbe3
    crashproof.explicit.fused_gravity
    crashproof.explicit.fused_tie_penalty
    crashproof.explicit.step_graph
    crashproof.explicit.step_guard

Initial state, control and output
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autosummary::
    :toctree: _autosummary

    crashproof.explicit.initial_state
    crashproof.explicit.handover
    crashproof.explicit.imperfection
    crashproof.explicit.sections
    crashproof.explicit.sensors
    crashproof.explicit.restart
    crashproof.explicit.vtk_out
    crashproof.explicit.agent_output
    crashproof.explicit.failure_index
    crashproof.explicit.interlaminar
    crashproof.explicit.section_shear
    crashproof.explicit.s4_kinematics
    crashproof.explicit.offset_surface
    crashproof.explicit.s4r_hourglass
    crashproof.explicit.c3d8r_hourglass
    crashproof.explicit.c3d10m
    crashproof.explicit.shell_viscosity
    crashproof.explicit.line_viscosity
    crashproof.explicit.step_bound
    crashproof.explicit.global_step
    crashproof.explicit.quasi_static
    crashproof.explicit.modes

Batches of models
~~~~~~~~~~~~~~~~~

.. autosummary::
    :toctree: _autosummary

    crashproof.explicit.batch_models
    crashproof.explicit.batch_contact

Deck readers
~~~~~~~~~~~~

.. autosummary::
    :toctree: _autosummary

    crashproof.radioss
    crashproof.abaqus
    crashproof.explicit.from_radioss
    crashproof.explicit.from_abaqus


Coupon solver
-------------

.. autosummary::
    :toctree: _autosummary

    crashproof.deck
    crashproof.build
    crashproof.hex8
    crashproof.solver
    crashproof.fused
    crashproof.batch
    crashproof.materials.basic
    crashproof.materials.ccf3d
    crashproof.materials.ccf3d_mat
    crashproof.coupon_output


Design studies
--------------

Parametric models, sets of designs and their evaluation (:doc:`design_studies`):

.. autosummary::
    :toctree: _autosummary

    crashproof.study
    crashproof.study.designs
    crashproof.study.deck
    crashproof.study.responses
    crashproof.study.driver
    crashproof.study.execute
    crashproof.study.analysis
    crashproof.study.cli


Run folders and build
---------------------

Run folders for AI agents and scripts (:doc:`explicit_agent_output`), and the
build of the compiled extensions:

.. autosummary::
    :toctree: _autosummary

    crashproof.results
    crashproof.results.writer
    crashproof.results.schema
    crashproof.results.metrics
    crashproof.results.units
    crashproof.results.cli
    crashproof.ext_build
