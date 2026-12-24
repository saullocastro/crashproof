Solids and solid-shells
=======================

One-point hexahedron
--------------------

:class:`~crashproof.explicit.hex8r.Hex8R` is the eight-node hexahedron with
the uniform strain of Flanagan and Belytschko (1981): the mean gradient
vectors integrated exactly, one stress point, the orthogonal hourglass
vectors of the same paper, and three hourglass controls: viscous
(OpenRadioss ``Isolid 1``), stiffness, and the physical stabilisation of
Belytschko and Bindeman (1993) as described for the HEPH element
(``Isolid 24``). The stress update is corotational (Green-Naghdi rotation of
the centre deformation gradient) or Jaumann (Hughes-Winget increment), the
bulk viscosity has the OpenRadioss or the Abaqus form (its work integrated
with the end-of-increment pressure, ``bv_energy='end'``, the default, or
with the mean of the start and end pressures, ``'trapezoid'``, consistent with the work of the nodal forces when the
pressure jumps within a few increments, as in a hard impact; see
:class:`~crashproof.explicit.hex8r.Hex8R`; the same option in TShell8, Tet4,
Tet10M and Penta6, torch and compiled; it changes energies only). It is the solid of
foam and honeycomb cores, impactors and fillers; with the Jaumann update and
the Abaqus bulk viscosity it is the Abaqus C3D8R. The node numbering is
that of C3D8R and ``/BRICK``. For bending-dominated solids prefer the
physical stabilisation, or the fully integrated C3D8 of the coupon solver.

In plasticity the stiffness and physical forms take, for the increment of
their elastic hourglass forces, the effective shear modulus of the
material's increment, `G^* = \Delta\boldsymbol s:\Delta\boldsymbol e /
(2\Delta\boldsymbol e:\Delta\boldsymbol e)`, bounded by `[0.03\,G, G]`
(``hg_plastic='tangent'``, ``hg_min``; the stabilisation follows the current
material stiffness, after Belytschko and Bindeman 1991 and Puso 2000).
Elastic increments keep `G`. With the elastic modulus in the plastic zone
(``hg_plastic='elastic'``, the form before 2026-12) a notched bar was 3-4 %
too stiff and failed at twice the Abaqus displacement, and the crushed
elements of a Taylor bar barely deformed. Inelastic blocks also take their
time step on the current geometry, density and compression rate
(``time_step='auto'``), as Abaqus/Explicit and OpenRadioss do; with the
initial step the crushed impact face of a Taylor bar became unstable.
Elastic blocks keep the initial step, so their results do not change.
:class:`~crashproof.explicit.foam.Hex8RAxes` is the same block handing its
element frames to an orthotropic material.


Solid-shell
-----------

:class:`~crashproof.explicit.tshell.TShell8` is an eight-node thick shell with
translational degrees of freedom only, the counterpart of ``/PROP/TSHELL``
with ``Isolid 15`` (HSEPH): one point in the plane and ``N`` Gauss points
through the thickness on the element axis, the assumed strain field of
Belytschko and Bindeman (1993) against shear and thickness (Poisson)
locking, physical stabilisation of the modes that the points do not see,
and a three-dimensional material at the points. The thickness direction is
that of the connectivity, from the face of nodes 1-4 to that of nodes 5-8.
Use it for thick walls (3D-printed walls, sandwich skins meshed with
solids) or where contact on both faces and through-thickness stresses are
needed; in the thin limit it does not lock (checked from `L/t = 10` to
1000) and in the thick limit it is the one-point hexahedron. Its
stabilisation is not scaled as in OpenRadioss, whose factors exist only in
its source (:ref:`explicit-not-supported`). In plasticity the increment of
its stabilisation forces takes, as in Hex8R above, the effective shear
modulus of the material's increment, here the mean through the thickness
of the moduli of the points, each bounded by `[0.03\,G, G]`
(``hg_plastic='tangent'``, ``hg_min``; `G` exactly when no point is
inelastic, so elastic runs do not change). Failure criteria wrapped around
its material receive an element length (``charlen_source``): `V^{1/3}`
by default, the square root of the mid-surface area (``'area'``) or the
time-step length (``'timestep'``).


Tetrahedra and wedges
---------------------

The blocks of :mod:`crashproof.explicit.tetpenta` mesh solids that cannot
be meshed with bricks (free-meshed parts, fillers, impact targets). They share
the kinematics of :class:`~crashproof.explicit.hex8r.Hex8R`: strain
increments on the mid-increment geometry, forces on the end geometry, the
Jaumann or corotational stress update, the bulk viscosity of Abaqus or
OpenRadioss, the solid materials and the failure and deletion machinery
(:class:`~crashproof.explicit.failure.FailureMaterial`, with ``npts`` the
number of points of the block). Several points are kept per element: the
element is deleted when any point (``erosion='any'``, default) or all points
fail. None of them has hourglass modes; only the six rigid motions have
zero energy (checked by finite differences on distorted elements).

* :class:`~crashproof.explicit.tetpenta.Tet4` (``/TETRA4``, Abaqus C3D4): the
  constant-strain tetrahedron, one point, the gradient vectors
  `\boldsymbol b_I = \partial V / \partial\boldsymbol x_I`, a quarter of the
  mass at each node. It locks in bending and for nearly incompressible
  material. ``pressure='nodal'`` (OpenRadioss ``Itetra4 = 3``) replaces the
  element pressure by the volume average of the nodal pressures of Bonet and
  Burton (1998), which removes the volumetric locking (tip deflection of a
  coarse cantilever at `\nu = 0.4995`: 0.05 of the beam value with the
  element pressure, 0.28 with the nodal pressure); it does not cure the
  shear locking of the linear field. The tip history of a cantilever agrees
  with OpenRadioss ``Itetra4 = 3`` to 2e-5; the internal energy of
  OpenRadioss is 4 % lower than the work of the load there, that of this
  block equal to it (the energy is computed with the averaged pressure that
  makes the forces).
* :class:`~crashproof.explicit.tetpenta.Tet10M` (``/TETRA10``, in the place of
  Abaqus C3D10M): the composite ten-node tetrahedron of Thoutireddy et al.
  (2002), after Guo, Ortiz, Belytschko and Repetto (2000). The element is
  split into twelve linear sub-tetrahedra about a centre node (the mean of the
  mid-edge nodes); the sub-tetrahedron strains are projected in `L^2` onto a
  linear field, evaluated at four points. The point weights are those of the
  projection metric, so the patch test holds also on curved elements. The
  lumped masses are those of the sub-tetrahedra: `\rho V/32` at the corners
  and `7\rho V/48` at the mid-edge nodes, positive, where the row sum of the
  quadratic tetrahedron gives negative corner masses. Abaqus describes C3D10M
  only by its properties (four points, lumped mass, robust in contact); its
  formulation is not published, so this block is a modified ten-node
  tetrahedron of the same kind, *not* C3D10M. OpenRadioss runs ``/TETRA10``
  as the quadratic tetrahedron with four points, which this block does not
  reproduce (a note is written when a deck is read). In bending it is
  stiffer than C3D10M on coarse meshes (cantilever tip deflection with two
  elements through the depth 0.92 of beam theory, C3D10M 0.99; with four
  0.97 and 0.99), because the projected linear strain of the sub-tetrahedra
  is not the exact strain of a quadratic field.
* :class:`~crashproof.explicit.tetpenta.Penta6` (``/PENTA6`` with
  ``/PROP/SOLID``, Abaqus C3D6): the six-node wedge with six points (three in
  the triangle times two along the axis) and the mean dilatation (B-bar) of
  Hughes (1980). The two points on the axis of the Abaqus/Standard C3D6 leave
  a spurious mode (the two triangles twisted in opposite directions give no
  strain on the axis), and the one point of Abaqus/Explicit (where C3D6 runs
  as C3D6R) needs hourglass coefficients that are not published; full
  integration needs neither. It is stiff in bending through the extrusion
  direction, as every fully integrated linear element; use wedges as
  fillers. OpenRadioss has ``/PENTA6`` only as a thick shell (``Isolid 15``,
  ``/PROP/TSHELL``); such parts are read as this solid with an issue.

**Time step.** For the multi-point blocks the bound `\omega^2 \le c^2\rho_0
\sum_g \sum_I |\boldsymbol B_{gI}|^2/(W_g m_I)` (Cauchy-Schwarz on the
Rayleigh quotient, with `c` the dilatational wave speed) gives the length
`L = 2(\rho_0\sum_g\sum_I|\boldsymbol B_{gI}|^2/(W_g m_I))^{-1/2}` and the
step `\Delta t = (L/c)(\sqrt{1+b_1^2} - b_1)` with the linear bulk viscosity
`b_1`. It is never above the exact stable step: 0.65-1.0 of it for ``Tet4``
(1.0 as `\nu \to 0.5`), 0.4-0.97 for ``Tet10M``. The OpenRadioss length of
the tetrahedron, an altitude, overestimates the exact step of the element by
up to 35 %, so it is not used; on the tetrahedral cantilever of the
verification the increment is 0.67 of that of OpenRadioss. For undistorted
shapes the composite
tetrahedron has 0.64 of the step of the four-node tetrahedron on the same
corners.

**Contact and output.**
:func:`~crashproof.explicit.tetpenta.external_faces` gives the outer faces
(triangles with the third node repeated, quadrilaterals of the wedges, each
ten-node face as its four flat triangles) as contact segments with their
elements, for :class:`~crashproof.explicit.contact.Surface` (deleted
elements remove their segments). The blocks write ``tet4``, ``tet10`` and
``wedge6`` cells to VTK, the result files and the agent output.
:func:`~crashproof.explicit.tetpenta.box_mesh` meshes a box with any of the
three elements, :func:`~crashproof.explicit.tetpenta.brick_to_tet_penta`
splits degenerated eight-node bricks (the reader does it for a part of
degenerated ``/BRICK`` with ``degenerated_bricks='split'``; the default
keeps them as ``Hex8R``, as before).

All three blocks (``Tet4`` with either pressure) have compiled C++/CUDA
versions, see :ref:`explicit-compiled-solids`. Not yet available for them:
selective mass scaling (:mod:`~crashproof.explicit.ams`) and the ``/INIBRI``
initial state.


References
----------

- Flanagan, D. P. and Belytschko, T. (1981). A uniform strain hexahedron and
  quadrilateral with orthogonal hourglass control. International Journal
  for Numerical Methods in Engineering, 17(5), 679-706.
  https://doi.org/10.1002/nme.1620170504
- Belytschko, T. and Bindeman, L. P. (1993). Assumed strain stabilization of
  the eight node hexahedral element. Computer Methods in Applied Mechanics
  and Engineering, 105(2), 225-260.
  https://doi.org/10.1016/0045-7825(93)90124-G
- Bonet, J. and Burton, A. J. (1998). A simple average nodal pressure
  tetrahedral element for incompressible and nearly incompressible dynamic
  explicit applications. Communications in Numerical Methods in Engineering,
  14(5), 437-449.
- Guo, Y., Ortiz, M., Belytschko, T. and Repetto, E. A. (2000). Triangular
  composite finite elements. International Journal for Numerical Methods in
  Engineering, 47(1-3), 287-316.
- Thoutireddy, P., Molinari, J. F., Repetto, E. A. and Ortiz, M. (2002).
  Tetrahedral composite finite elements. International Journal for
  Numerical Methods in Engineering, 53(6), 1337-1351.
  https://doi.org/10.1002/nme.338
- Hughes, T. J. R. (1980). Generalization of selective integration
  procedures to anisotropic and nonlinear media. International Journal for
  Numerical Methods in Engineering, 15(9), 1413-1418.
  https://doi.org/10.1002/nme.1620150914
