The C3D8 element
================

The element is the 8-node trilinear hexahedron with the node numbering and
the integration point order of the Abaqus C3D8 element: 2 x 2 x 2 Gauss
points, with the volumetric part of the strain taken from the element mean
(mean dilatation, also called selectively reduced integration). This chapter
gives the interpolation, the strain increment with the mean-dilatation
correction, the internal force and the element lengths used by the time
integration, the mass scaling, the bulk viscosity and the material. The
batched routines are in :mod:`crashproof.hex8`; the increment that uses them
is :meth:`crashproof.solver.Solver.step`, and its compiled counterpart is the
element routine of ``csrc/fex_core.h``.


Interpolation and gradients
---------------------------

With the natural coordinates `(\xi_a, \eta_a, \zeta_a) \in \{-1, 1\}^3` of
the nodes (``NXI``, ``NETA``, ``NZETA``), the shape functions are

.. math::
    :label: c3-N

    N_a(\xi, \eta, \zeta) = \frac{1}{8} (1 + \xi_a \xi)
                            (1 + \eta_a \eta) (1 + \zeta_a \zeta),
    \qquad a = 1, \dots, 8,

evaluated at the Gauss points `\pm 1/\sqrt{3}` with unit weights, `\xi`
running fastest, then `\eta`, then `\zeta` (:func:`.shape_tables`). On a
configuration with nodal coordinates `\boldsymbol{x}_a`, the Jacobian matrix
and the Cartesian derivatives at the point `g` are (:func:`.gradients`)

.. math::
    :label: c3-J

    \boldsymbol{J}_g = \sum_a \boldsymbol{x}_a \otimes
    \frac{\partial N_a}{\partial \boldsymbol{\xi}}(\boldsymbol{\xi}_g),
    \qquad
    \frac{\partial N_a}{\partial \boldsymbol{x}} =
    \boldsymbol{J}_g^{-\top} \frac{\partial N_a}{\partial \boldsymbol{\xi}},

and `\det \boldsymbol{J}_g` is the volume carried by the point; the element
volume is `V = \sum_g \det \boldsymbol{J}_g`. The 3 x 3 inverses and
determinants are written with explicit cofactors (:func:`.inv3`,
:func:`.det3`), so that they run as element-wise operations on the GPU.

In one increment the gradients are needed on two configurations: the end of
the increment, `\boldsymbol{x}_{n+1} = \boldsymbol{X} +
\boldsymbol{u}_{n+1}`, for the stresses and the internal force, and the
midpoint configuration `\boldsymbol{x}_{mid} = \boldsymbol{x}_{n+1} -
\Delta \boldsymbol{u} / 2`, for the strain increment.


Strain increment and mean dilatation
------------------------------------

The gradient of the displacement increment with respect to the midpoint
configuration at the point `g` is

.. math::
    :label: c3-G

    \boldsymbol{G}_g = \sum_a \Delta \boldsymbol{u}_a \otimes
    \frac{\partial N_a}{\partial \boldsymbol{x}_{mid}}(\boldsymbol{\xi}_g),

and its symmetric part, `\Delta \boldsymbol{\varepsilon}_g =
\mathrm{sym}\, \boldsymbol{G}_g`, is the strain increment of the point; the
skew part `\boldsymbol{W}_g = \mathrm{skew}\, \boldsymbol{G}_g` is the
spin increment used in :doc:`kinematics_frames`. Evaluating the gradient on
the midpoint configuration makes the increment second-order accurate in
`\Delta \boldsymbol{u}` for large rotations; it is the midpoint
integration of the rate of deformation of Hughes and Winget (1980).

A fully integrated trilinear hexahedron locks when the material is nearly
incompressible, as the perfectly plastic nylon is in plastic flow, because
the eight points impose too many constraints on the volume change. The
volumetric part of the strain increment is therefore replaced by its
volume average over the element, `\Delta \bar{\varepsilon}_{vol}`
(``trbar``):

.. math::
    :label: c3-md

    \Delta \bar{\varepsilon}_{vol} =
    \frac{\sum_g \mathrm{tr}\, \boldsymbol{G}_g \,
          \det \boldsymbol{J}^{mid}_g}{V_{mid}}, \qquad
    \Delta \boldsymbol{\varepsilon}_g \leftarrow
    \Delta \boldsymbol{\varepsilon}_g + \frac{1}{3}
    \left( \Delta \bar{\varepsilon}_{vol} - \mathrm{tr}\, \boldsymbol{G}_g
    \right) \boldsymbol{I} .

This is the mean dilatation formulation of Nagtegaal, Parks and Rice (1974),
in the form of the selective integration of Hughes (1980): the deviatoric
part is integrated at the eight points, the volumetric part once per
element. The 2 x 2 x 2 rule integrates the deviatoric part fully, so the
element has no hourglass modes and needs no hourglass control.


Internal force
--------------

With the Cauchy stress `\boldsymbol{\sigma}_g` of each point in global axes,
obtained from the stress in the material frame and the bulk viscosity
pressure (:doc:`kinematics_frames`, :doc:`bulk_viscosity`), its mean stress
`p_g = \mathrm{tr}\, \boldsymbol{\sigma}_g / 3`, and the element mean
gradient on the current configuration,

.. math::
    :label: c3-bbar

    \bar{\boldsymbol{b}}_a = \frac{1}{V} \sum_g
    \frac{\partial N_a}{\partial \boldsymbol{x}}(\boldsymbol{\xi}_g)
    \det \boldsymbol{J}_g ,

the internal force of node `a` is

.. math::
    :label: c3-fint

    \boldsymbol{f}_a = \sum_g \left[ \boldsymbol{\sigma}_g
    \frac{\partial N_a}{\partial \boldsymbol{x}}
    + p_g \left( \bar{\boldsymbol{b}}_a -
    \frac{\partial N_a}{\partial \boldsymbol{x}} \right) \right]
    \det \boldsymbol{J}_g ,

the work-conjugate of :eq:`c3-md`: the deviatoric stress works on the point
gradients, the mean stress on the mean gradient. The element forces are
summed into the nodes (``index_add_`` in the torch solver, an ordered gather
in the fused one, see :doc:`implementation`). Deleted elements contribute
no force.


Element lengths
---------------

Three lengths of an element are used, all computed on the geometry at hand
by :func:`.element_geometry`:

* **Flanagan-Belytschko length.** With the integrated gradients
  `\boldsymbol{b}_a = \sum_g \partial N_a / \partial \boldsymbol{x} \,
  \det \boldsymbol{J}_g`,

  .. math::
      :label: c3-Lfb

      L^{FB} = \frac{V}{\sqrt{2 \sum_a |\boldsymbol{b}_a|^2}} ,

  from the integrated gradients of the uniform strain hexahedron of
  Flanagan and Belytschko (1981); the stable increment of an element with
  dilatational wave speed `c` is estimated as `L^{FB} / c`. For a cube of
  edge `h`,
  `L^{FB} = h / \sqrt{3}`. It sets the stable increment :eq:`ei-dt`, the
  mass scaling of new meshes :eq:`ei-ms`, and, on the current
  configuration, the length `L_e` of the bulk viscosity.
* **Characteristic length of the material**, `L_c = V^{1/3}` of the
  current volume, passed to the material as the length of the crack band
  regularisation of ``ccf3d`` (``charlen``), see :doc:`materials`.
* ``L_area`` and ``L_minedge``, the volume over the largest face area and
  the shortest edge, kept for comparisons with other length definitions.


References
----------

* Flanagan, D. P., and Belytschko, T. (1981). A uniform strain hexahedron
  and quadrilateral with orthogonal hourglass control. *International
  Journal for Numerical Methods in Engineering*, 17(5), 679-706.
  https://doi.org/10.1002/nme.1620170504
* Hughes, T. J. R. (1980). Generalization of selective integration
  procedures to anisotropic and nonlinear media. *International Journal
  for Numerical Methods in Engineering*, 15(9), 1413-1418.
  https://doi.org/10.1002/nme.1620150914
* Hughes, T. J. R., and Winget, J. (1980). Finite rotation effects in
  numerical integration of rate constitutive equations arising in
  large-deformation analysis. *International Journal for Numerical Methods
  in Engineering*, 15(12), 1862-1867. https://doi.org/10.1002/nme.1620151210
* Nagtegaal, J. C., Parks, D. M., and Rice, J. R. (1974). On numerically
  accurate finite element solutions in the fully plastic range. *Computer
  Methods in Applied Mechanics and Engineering*, 4(2), 153-177.
  https://doi.org/10.1016/0045-7825(74)90032-2
