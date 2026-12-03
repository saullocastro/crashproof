API reference
=============

The package has no top-level imports: each module is imported by its full
name, e.g. ``from fextorch.solver import Model, Solver`` or
``from fextorch.explicit.solver import CrashSolver``. The pages below
render the docstrings of the modules (levels 1 and 2, see
:doc:`documentation_levels`). The compiled increment in ``csrc/`` has no
Python API of its own; it is reached through :class:`.FusedSolver` and
documented in :doc:`implementation`.

.. autosummary::
    :toctree: _autosummary

    fextorch.deck
    fextorch.build
    fextorch.hex8
    fextorch.solver
    fextorch.fused
    fextorch.batch
    fextorch.materials.basic
    fextorch.materials.ccf3d
    fextorch.materials.ccf3d_mat

The general explicit solver of thin-walled and crash models, see
:doc:`explicit_overview`, and the reader of OpenRadioss decks:

.. autosummary::
    :toctree: _autosummary

    fextorch.radioss
    fextorch.explicit.model
    fextorch.explicit.solver
    fextorch.explicit.shell4
    fextorch.explicit.shell3
    fextorch.explicit.shell4fi
    fextorch.explicit.tshell
    fextorch.explicit.hex8r
    fextorch.explicit.cohesive
    fextorch.explicit.beam
    fextorch.explicit.spring
    fextorch.explicit.joints
    fextorch.explicit.plane_stress
    fextorch.explicit.solid_materials
    fextorch.explicit.tabulated
    fextorch.explicit.failure
    fextorch.explicit.anisotropic
    fextorch.explicit.composite
    fextorch.explicit.foam
    fextorch.explicit.rigid
    fextorch.explicit.rbe
    fextorch.explicit.tied
    fextorch.explicit.rwall
    fextorch.explicit.rwall_shapes
    fextorch.explicit.contact
    fextorch.explicit.contact_extra
    fextorch.explicit.pressure
    fextorch.explicit.admas
    fextorch.explicit.ams
    fextorch.explicit.initial_state
    fextorch.explicit.imperfection
    fextorch.explicit.sections
    fextorch.explicit.sensors
    fextorch.explicit.damping
    fextorch.explicit.restart
    fextorch.explicit.vtk_out
    fextorch.explicit.from_radioss
