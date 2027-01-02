Choosing an element
===================

All elements of the general solver can be combined in one model. Shells,
beams and beam-type springs need nodes with rotations; the solids, the
solid-shell, the cohesive elements and the trusses use the translations only. A shell that
shares only one row of nodes with a solid is therefore hinged there. Where the
joint must carry a moment, connect it with a rigid element
(:doc:`constraints`).

.. list-table::
    :header-rows: 1
    :widths: 30 35 35

    * - Situation
      - Element
      - Remarks
    * - thin metal walls in crush (tubes, crash boxes)
      - :class:`~crashproof.explicit.shell4.ShellQEPH`, ``N = 5``
      - one-to-one with OpenRadioss ``Ishell 24``; check ``ALLHG``
    * - decks written for ``Ishell`` 1 or 4
      - :class:`~crashproof.explicit.shell4.Shell4`
      - same hourglass control as the deck
    * - buckling-sensitive walls, coarse meshes in bending
      - :class:`~crashproof.explicit.shell4fi.Shell4FI`
      - no hourglass modes, four points per layer
    * - mesh transitions, triggers
      - :class:`~crashproof.explicit.shell3.Shell3`
      - stiff in bending; keep few
    * - laminated walls
      - any shell above with a
        :class:`~crashproof.explicit.composite.LayeredSection`
      - ply angles, ply materials, see :doc:`composites`
    * - thick walls, through-thickness stress
      - :class:`~crashproof.explicit.tshell.TShell8`
      - translations only; ``N`` points through the thickness
    * - cores, fillers, impactors
      - :class:`~crashproof.explicit.hex8r.Hex8R`
      - physical stabilisation for bending; with large folds ``hourglass='enhanced'`` (C3D8R of Abaqus), which gives no energy back that it did not take
    * - free-meshed solids, impact targets
      - :class:`~crashproof.explicit.tetpenta.Tet10M`
      - positive masses, no hourglass; step about 0.64 of ``Tet4``. :class:`~crashproof.explicit.c3d10m.C3D10M`, the element of Abaqus decks, is softer in folding walls
    * - tetrahedral meshes, coarse or cheap
      - :class:`~crashproof.explicit.tetpenta.Tet4`
      - stiff in bending; ``pressure='nodal'`` near incompressibility
    * - wedge fillers in brick meshes
      - :class:`~crashproof.explicit.tetpenta.Penta6`
      - six points, mean dilatation
    * - adhesive joints, delamination
      - :class:`~crashproof.explicit.cohesive.Cohesive8`
      - fracture energies in force per length
    * - delamination between shells with different meshes
      - :class:`~crashproof.explicit.cohesive_contact.CohesiveContact`
      - nodes of one layer on the segments of the other
    * - spot welds, rivets
      - :class:`~crashproof.explicit.fastener.Fasteners`
      - independent of the meshes, see :doc:`fasteners`
    * - thin-walled or solid profiles that form plastic hinges or break
      - :class:`~crashproof.explicit.fibre_beam.FibreBeam`
      - yield and failure per section point; the section keeps its shape (no local buckling)
    * - existing Abaqus decks with ``B32``
      - :class:`~crashproof.explicit.quadratic_beam.QuadraticBeam`
      - three nodes, may be curved; shorter time step than two ``B31`` of half the length
    * - bars, cables, tie rods
      - :class:`~crashproof.explicit.truss.Truss`
      - no bending; may buckle only as a chain of bars
    * - connectors, frames, mechanisms
      - :class:`~crashproof.explicit.beam.Beam`,
        :class:`~crashproof.explicit.spring.Spring13`,
        :class:`~crashproof.explicit.joints.KJoint2`
      - rigid bodies collect their forces

The element time steps follow those of the corresponding OpenRadioss
elements, checked against its runs for the shells and the hexahedron, so a
deck read from OpenRadioss runs with nearly the same increment.


Shells or solids
----------------

Use shells for a wall that is thin compared with the length over which it
bends. They need one element through the thickness and their time step hardly
depends on it, while the step of a solid is set by its smallest dimension.
Use solids or the solid-shell where the stress through the thickness, the
contact on both faces, or a massive part matters.


One point or full integration
-----------------------------

The one-point elements (``Shell4``, ``ShellQEPH``, ``Hex8R``, ``TShell8``)
evaluate the material once per layer and control the hourglass modes that the
point does not see. With a physical stabilisation (``ShellQEPH``, ``TShell8``,
the ``'physical'`` form of ``Hex8R``) there is no coefficient to tune; with the
viscous or stiffness forms check ``ALLHG``. ``Shell4FI`` and the tetrahedra
and wedges have no hourglass modes. The linear tetrahedron and the wedge pay
for it with locking in bending, see :doc:`solids`.


Points through the thickness
----------------------------

Five points are the default of the shells. One point gives a membrane, whose
nodal rotations have almost no stiffness. For plies modelled as separate shell
layers use at least two points per layer, see :doc:`cohesive_zone`.


Delamination
------------

Between layers with matching meshes use
:class:`~crashproof.explicit.cohesive.Cohesive8`. Between stacked shells with
different meshes use
:class:`~crashproof.explicit.cohesive_contact.CohesiveContact`. Both have the
same traction-separation law, see :doc:`cohesive_zone`.


Compiled or torch
-----------------

The choice of element also decides the speed:
:doc:`compiled_blocks` lists the combinations of element and material that
have a compiled version. One block that stays in torch keeps the whole model
out of the device-time mode of the GPU, see :doc:`implementation`.


Coupon solver
-------------

The coupon solver has one element, the fully integrated C3D8 with mean
dilatation, see :doc:`c3d8_element`. The general solver has no fully
integrated hexahedron.
