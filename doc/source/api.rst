API reference
=============

The package has no top-level imports: each module is imported by its full
name, e.g. ``from fextorch.solver import Model, Solver``. The pages below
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
