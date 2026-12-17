Mass scaling in the general solver
==================================

The increment of an explicit analysis is bounded by the highest frequency of
the mesh, i.e. by its smallest or stiffest element. A crush test lasts
milliseconds to tens of milliseconds, a quasi-static test far longer, and a
few small elements can make either very expensive. Mass scaling adds mass to
raise the stable increment; the question is where the mass goes and what it
does to the response. The solver offers the two forms of OpenRadioss.


Conventional mass scaling
-------------------------

With a target increment ``dt_min_target`` the mass of every element whose
time step is below the target is increased until its step reaches it; the
increment is then fixed at the target. This is the mass scaling of the
coupon solver (:doc:`explicit_integration`) and of the OpenRadioss options
``/DT/NODA/CST``, ``/DT/SHELL/CST`` and ``/DT/BRICK/CST``. OpenRadioss adds
the mass per node from a nodal time step, the solver per element from the
element time step: the same increment, a slightly different distribution of
the added mass. With ``/DT/NODA/CST`` and contacts, the interface
stiffness also enters the nodal time step, as in OpenRadioss, through
:class:`~crashproof.explicit.from_radioss.NodalContactMassScaling`, which adds
the mass the contacts need at each increment.

The added mass is real mass: it moves with the element in every mode, adds
kinetic energy and inertia forces, and changes the response in proportion to
its share of the total mass. Keep it small in the parts that matter, and
report the mass change.


Selective mass scaling
----------------------

:class:`~crashproof.explicit.ams.AMS` (``/AMS`` with ``/DT/AMS``) adds to the
lumped mass matrix a non-diagonal mass per element,

.. math::

    \Delta\mathbf M_e = \kappa_e\,(n\,\mathbf I - \mathbf 1\mathbf 1^T),

over the `n` nodes of the element and each translation direction, in the
form of Olovsson et al. (2005). Its rows sum to zero: a rigid translation of
the element sees no added mass, so the total mass, the linear momentum and
the rigid-body translations are those of the lumped mass, and only the
deformation modes of the element become heavier. The factor `\kappa_e`
follows from the added mass that brings the element time step to the
target; its scaling for shells and solids and the update rule are the
conventions of OpenRadioss (Notes of :class:`~crashproof.explicit.ams.AMS`).

The price is that the mass matrix `\hat{\mathbf M}` is no longer diagonal:
the accelerations solve `\hat{\mathbf M}\mathbf a = \mathbf f` at every
increment, by a Jacobi-preconditioned conjugate-gradient method. The
products with `\hat{\mathbf M}` are evaluated element by element and summed
to the nodes by segmented sums, with no assembled matrix, on the CPU and the
GPU alike; a few iterations per increment suffice because the matrix is
dominated by its diagonal (about five on a clamped plate with a fourfold
increment). Prescribed translations are eliminated and their reactions are
those of the scaled mass; rigid bodies whose nodes belong to scaled elements
enter the system with their six accelerations. The kinetic energy of the
added mass is part of ``ALLKE``.

Under selective mass scaling the solver sets the increment itself and, as
OpenRadioss under ``/DT/AMS``, without the contact time step.


Which to use
------------

* No mass scaling for impact, where the inertia of the deforming parts is
  the physics and the time scale is short; also for any run used as the
  reference of the others.
* Conventional mass scaling when only a few elements are small (a trigger,
  a weld line) and the added mass is a negligible share of the moving mass.
* Selective mass scaling for slow crush and quasi-static tests of whole
  thin-walled structures: it raises the increment several times while the
  low modes, which carry the global response, are nearly unchanged, at the
  cost of the iterative solve. It is not combined with the RBE elements.

Always compare one case with and without mass scaling before using it in a
study.


References
----------

- Olovsson, L., Simonsson, K. and Unosson, M. (2005). Selective mass scaling
  for explicit finite element analyses. International Journal for Numerical
  Methods in Engineering, 63(10), 1436-1445.
  https://doi.org/10.1002/nme.1293
- Hestenes, M. R. and Stiefel, E. (1952). Methods of conjugate gradients for
  solving linear systems. Journal of Research of the National Bureau of
  Standards, 49(6), 409. https://doi.org/10.6028/jres.049.044
