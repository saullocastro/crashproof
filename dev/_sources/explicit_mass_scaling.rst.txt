Mass scaling
============

The increment of an explicit analysis is bounded by the highest frequency of
the mesh, i.e. by its smallest or stiffest element. A crush test lasts
milliseconds to tens of milliseconds, a quasi-static test far longer, and a
few small elements can make either very expensive. Mass scaling adds mass to
raise the stable increment; the question is where the mass goes and what it
does to the response. The general solver offers the two forms of
OpenRadioss, and the coupon solver the fixed mass scaling of Abaqus/Explicit.


Conventional mass scaling
-------------------------

With a target increment ``dt_min_target`` the mass of every element whose
time step is below the target is increased until its step reaches it; the
increment is then fixed at the target. This is the mass scaling of the
Abaqus ``*FIXED MASS SCALING`` with ``TYPE=BELOW MIN`` and of the OpenRadioss options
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

Under selective mass scaling the solver sets the increment itself. The added
mass does not resist a motion that a patch of elements has in common, so a
contact spring still needs its own time step. By default the increment is
shortened before a pair can touch, and it returns to the target when no pair is
in reach. In a long contact of full stiffness the gain in time is therefore
small. OpenRadioss leaves the contact time step out under ``/DT/AMS``; so does
``AMS(..., contact_dt=False)``, with a warning when a contact needs a shorter
increment. The motion can then be wrong while the energy balance looks right: a
clearly negative ``ALLCT`` is the sign. Rigid walls and nodal damping act on the
scaled mass, and the energy balance can be judged as in other runs.

The equations are solved to the tolerance ``tol``, by default 1e-5. OpenRadioss
uses 1e-3, which gave displacement errors of up to 5 % in small impact models;
the energy balance does not show them.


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


Fixed mass scaling of the coupon solver
---------------------------------------

The coupon decks use ``*Fixed Mass Scaling, type=BELOW MIN, dt=...``: the
density of every element whose own stable increment is below the target
`\Delta t^{ms}` (``mass_scaling_dt``) is multiplied once, before the
analysis, by

.. math::
    :label: ei-ms

    s_e = \left( \frac{\Delta t^{ms}}{\Delta t_e} \right)^2, \qquad
    \Delta t_e = f_e \left( \sqrt{1 + b_1^2} - b_1 \right)
    \frac{L_e}{\sqrt{M_e / \rho_e}},

:meth:`.Model.abaqus_element_dt` and :meth:`.Model.mass_scale_factors`.
The target sets the mass, not the increment: the increment of the analysis
is still :eq:`ei-dt`. The ingredients of :eq:`ei-ms` were identified on an
Abaqus data check of a coupon deck, by comparing the element stable
increments and mass-scaling factors that Abaqus reports with the formula:

* the factors times the row-sum lumped mass :eq:`ei-mass` give the mass
  change reported by Abaqus (+319.40 % on the open-hole coupon), so the
  lumped mass is the same;
* the modulus `M_e` is `\lambda + 2 \mu` for the nylon; for the user
  material, Abaqus derives a modulus of its own, 12,026.115 MPa for the
  properties of the coupons, found from the box-shaped elements, and stored
  as ``ms_modulus`` of :class:`crashproof.materials.ccf3d_mat.CCF3D`;
* for the user-material elements Abaqus scales to 0.95 of the target, the
  factor `f_e` (``ms_dt_factor``); `f_e = 1` for the other materials;
* the length `L_e` equals the Flanagan-Belytschko length for thin box
  elements, but not for thick or distorted ones, where the ratio of the two
  lies between 0.82 and 1.0.

Because of the last point, the formula reproduces Abaqus exactly only on
box-shaped meshes. For a reference deck, the element factors are therefore
read from an Abaqus data check run of that deck, converted to the element
order of the model by ``verif/emsf_to_npz.py`` and passed as ``ms_factor``
to :func:`.model_from_deck`, which stores them in ``ms_factor_override``.
On the notched strip of :doc:`verification` the exported factors give a mass
change of +419.408 % (Abaqus: 419.4 %), the formula +435 %. New meshes,
without an Abaqus run, use the formula with the Flanagan-Belytschko length.

The scaled density enters the mass and the wave speeds of :eq:`ei-dt` and
of the bulk viscosity.


References
----------

- Olovsson, L., Simonsson, K. and Unosson, M. (2005). Selective mass scaling
  for explicit finite element analyses. International Journal for Numerical
  Methods in Engineering, 63(10), 1436-1445.
  https://doi.org/10.1002/nme.1293
- Hestenes, M. R. and Stiefel, E. (1952). Methods of conjugate gradients for
  solving linear systems. Journal of Research of the National Bureau of
  Standards, 49(6), 409. https://doi.org/10.6028/jres.049.044
