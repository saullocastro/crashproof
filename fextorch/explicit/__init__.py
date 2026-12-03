r"""
General explicit solver (:mod:`fextorch.explicit`)
==================================================

Nodes with three or six degrees of freedom, element blocks (shells, solids), rigid bodies, contact
and mass scaling, integrated with central differences. The torch implementation here is the
reference of the fused kernels in ``csrc/``. The coupon solver :mod:`fextorch.solver` is separate.

.. autosummary::
    :toctree: _autosummary

    fextorch.explicit.model
    fextorch.explicit.solver
    fextorch.explicit.shell4
    fextorch.explicit.shell3
    fextorch.explicit.shell4fi
    fextorch.explicit.cohesive
    fextorch.explicit.beam
    fextorch.explicit.spring
    fextorch.explicit.tied
    fextorch.explicit.rigid
    fextorch.explicit.rwall
    fextorch.explicit.contact
    fextorch.explicit.admas
    fextorch.explicit.ams
    fextorch.explicit.plane_stress
    fextorch.explicit.composite
    fextorch.explicit.tshell
    fextorch.explicit.contact_extra
    fextorch.explicit.rwall_shapes
    fextorch.explicit.pressure
    fextorch.explicit.joints
    fextorch.explicit.rbe
    fextorch.explicit.vtk_out
    fextorch.explicit.restart
    fextorch.explicit.damping
    fextorch.explicit.sensors
    fextorch.explicit.sections
    fextorch.explicit.imperfection
    fextorch.explicit.initial_state
    fextorch.explicit.failure
    fextorch.explicit.tabulated
    fextorch.explicit.foam
    fextorch.explicit.anisotropic
    fextorch.explicit.solid_materials
    fextorch.explicit.from_radioss
"""
