API reference
=============

The package has no top-level imports: each module is imported by its full
name, e.g. ``from crashproof.solver import Model, Solver`` or
``from crashproof.explicit.solver import CrashSolver``. The pages below
render the docstrings of the modules (levels 1 and 2, see
:doc:`documentation_levels`). The compiled increment in ``csrc/`` has no
Python API of its own; it is reached through :class:`.FusedSolver` and
documented in :doc:`implementation`.

.. autosummary::
    :toctree: _autosummary

    crashproof.deck
    crashproof.abaqus
    crashproof.build
    crashproof.hex8
    crashproof.solver
    crashproof.fused
    crashproof.ext_build
    crashproof.batch
    crashproof.materials.basic
    crashproof.materials.ccf3d
    crashproof.materials.ccf3d_mat

The general explicit solver of thin-walled and crash models, see
:doc:`explicit_overview`, and the readers of OpenRadioss and Abaqus decks:

.. autosummary::
    :toctree: _autosummary

    crashproof.radioss
    crashproof.explicit.model
    crashproof.explicit.solver
    crashproof.explicit.shell4
    crashproof.explicit.shell3
    crashproof.explicit.shell4fi
    crashproof.explicit.tshell
    crashproof.explicit.hex8r
    crashproof.explicit.tetpenta
    crashproof.explicit.cohesive
    crashproof.explicit.cohesive_contact
    crashproof.explicit.beam
    crashproof.explicit.beam_sections
    crashproof.explicit.fibre_beam
    crashproof.explicit.truss
    crashproof.explicit.abaqus_beams
    crashproof.explicit.spring
    crashproof.explicit.joints
    crashproof.explicit.plane_stress
    crashproof.explicit.solid_materials
    crashproof.explicit.hyperelastic
    crashproof.explicit.tabulated
    crashproof.explicit.failure
    crashproof.explicit.ductile
    crashproof.explicit.anisotropic
    crashproof.explicit.composite
    crashproof.explicit.ply_damage
    crashproof.explicit.foam
    crashproof.explicit.rigid
    crashproof.explicit.rbe
    crashproof.explicit.tied
    crashproof.explicit.rwall
    crashproof.explicit.rwall_shapes
    crashproof.explicit.contact
    crashproof.explicit.contact_extra
    crashproof.explicit.pressure
    crashproof.explicit.determinism
    crashproof.explicit.distributed
    crashproof.explicit.admas
    crashproof.explicit.ams
    crashproof.explicit.initial_state
    crashproof.explicit.handover
    crashproof.explicit.pretension
    crashproof.explicit.imperfection
    crashproof.explicit.sections
    crashproof.explicit.sensors
    crashproof.explicit.damping
    crashproof.explicit.restart
    crashproof.explicit.vtk_out
    crashproof.explicit.agent_output
    crashproof.explicit.from_radioss
    crashproof.explicit.from_abaqus

Run folders for AI agents and scripts (:doc:`explicit_agent_output`):

.. autosummary::
    :toctree: _autosummary

    crashproof.results
    crashproof.results.writer
    crashproof.results.schema
    crashproof.results.metrics
    crashproof.results.units
    crashproof.results.cli
    crashproof.coupon_output
