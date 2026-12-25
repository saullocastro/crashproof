Materials of the general solver
===============================

The element blocks call a *point material* at each integration point. Two
interfaces exist, both on batches of points as torch tensors:

* the plane-stress interface of the shell points
  (:mod:`crashproof.explicit.plane_stress`): in-plane strain increments
  (11, 22, 12) in the corotational frame of the point, the stress at the
  start of the increment and the state variables; it returns the new stress,
  the state variables, the dissipated energy density and the thickness
  strain increment that keeps `\sigma_{33} = 0`;
* the three-dimensional interface of the solid points
  (:mod:`crashproof.explicit.solid_materials`): six strain increments with
  engineering shear in the element frame.

Both carry the density, the modulus of the wave speed used for the time
step and a deletion flag per point. The transverse shear of the shells is
elastic and handled by the elements. Any object with this interface can be
given to a block, which is how the failure criteria, the layered sections
and the anisotropic laws plug in without changes of the elements.

The chapters below group the materials by what they describe. The table of
:doc:`features` lists every law with its OpenRadioss and Abaqus keyword. The
materials of the coupon solver have another interface, see :doc:`materials`.

.. toctree::
    :maxdepth: 1

    metals
    failure
    composites
    hyperelastic
    foams
