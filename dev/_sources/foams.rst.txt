Foams and honeycombs
====================

For the cores of filled and sandwich absorbers, with the solid interface:

* :class:`~crashproof.explicit.foam.TabulatedFoam` (``/MAT/LAW70``): nonlinear
  elastic foam following tabulated stress-strain curves for several strain
  rates, with unloading by curves or by a hysteresis factor and the rate
  filter of the law;
* :class:`~crashproof.explicit.foam.Honeycomb` (``/MAT/LAW28``): orthotropic,
  uncoupled directions with tabulated limit stresses and failure by tension
  or shear strain, in material axes fixed in the element frame
  (:class:`~crashproof.explicit.foam.Hex8RAxes`,
  :func:`~crashproof.explicit.foam.material_axes`).

Both are compiled on ``Hex8R``, ``Hex8RAxes`` and ``Tet4`` with the element
pressure; on the other solid blocks they run in torch
(:ref:`explicit-compiled-solids`).
