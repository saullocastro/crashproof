r"""
General explicit solver (:mod:`crashproof.explicit`)
====================================================

Nodes with three or six degrees of freedom, element blocks (shells, solids), rigid bodies, contact
and mass scaling, integrated with central differences. The torch implementation here is the
reference of the fused kernels in ``csrc/``. The coupon solver :mod:`crashproof.solver` is separate.

.. autosummary::
    :toctree: _autosummary

    crashproof.explicit.model
    crashproof.explicit.solver
    crashproof.explicit.shell4
    crashproof.explicit.shell3
    crashproof.explicit.shell4fi
    crashproof.explicit.shell_viscosity
    crashproof.explicit.cohesive
    crashproof.explicit.beam
    crashproof.explicit.beam_sections
    crashproof.explicit.fibre_beam
    crashproof.explicit.truss
    crashproof.explicit.spring
    crashproof.explicit.tied
    crashproof.explicit.rigid
    crashproof.explicit.rwall
    crashproof.explicit.contact
    crashproof.explicit.admas
    crashproof.explicit.ams
    crashproof.explicit.plane_stress
    crashproof.explicit.composite
    crashproof.explicit.tshell
    crashproof.explicit.tetpenta
    crashproof.explicit.contact_extra
    crashproof.explicit.rwall_shapes
    crashproof.explicit.pressure
    crashproof.explicit.joints
    crashproof.explicit.rbe
    crashproof.explicit.vtk_out
    crashproof.explicit.restart
    crashproof.explicit.damping
    crashproof.explicit.distributed
    crashproof.explicit.sensors
    crashproof.explicit.sections
    crashproof.explicit.imperfection
    crashproof.explicit.initial_state
    crashproof.explicit.failure
    crashproof.explicit.tabulated
    crashproof.explicit.foam
    crashproof.explicit.anisotropic
    crashproof.explicit.solid_materials
    crashproof.explicit.from_radioss
    crashproof.explicit.from_abaqus
"""
