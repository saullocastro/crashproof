Elements of the general solver
==============================

Every element type is an *element block*: one object that holds the
connectivity, the section data, the material and the state of a group of
elements, and that implements the interface the solver calls
(:doc:`explicit_overview`): ``setup(solver)``, ``masses()`` for the lumped
mass and rotary inertia, ``stable_dt()`` (and, for the shells,
``stable_dt_current(solver)`` on the current geometry), ``forces(solver,
dt)``, which updates the state from the half-step velocities and adds the
nodal forces and moments, and the cumulative energies ``eint`` (internal,
including hourglass) and ``ehg`` (hourglass) per element. Eroded elements
are flagged in ``active``; they give no force and their state is frozen.

The formulations are written out, with their sources, in the Notes of each
class; this chapter places them side by side.


Shells with one in-plane point
------------------------------

The workhorse of crash analysis is the four-node shell with one integration
point in its plane and ``N`` points through the thickness. Its kinematics
are corotational: at every increment an element frame is built on the
current nodes, the velocities and angular velocities are expressed in it and
the stresses are stored in it, so that rigid rotations produce no strain.
Membrane strain rates, curvature rates and transverse shear rates come from
the shape-function derivatives at the centre (Belytschko, Lin and Tsay,
1984), and the material is integrated at the points through the thickness
in plane stress (:doc:`explicit_materials`). One point in the plane leaves
the hourglass modes of the bilinear quadrilateral without stiffness, and the
blocks differ in how they control them:

* :class:`~crashproof.explicit.shell4.Shell4`, the OpenRadioss ``Ishell`` 1
  and 4: hourglass forces from the hourglass velocities in the manner of
  Belytschko and Tsay (1983), a viscous-elastic perturbation; ``Ishell 4``
  adds the warping correction of the mode shapes. Cheap and robust; the
  result depends on the hourglass coefficients, and the hourglass energy has
  to be checked.
* :class:`~crashproof.explicit.shell4.ShellQEPH`, ``Ishell 24`` (QEPH): the
  physical stabilisation of Zeng and Combescure (1998) with the
  assumed-strain projection of Belytschko and Leviathan (1994): the
  hourglass forces follow from the elastic (and elasto-plastic, scaled at
  yield) response of the mode, so the element bends and warps correctly
  with one point and the coefficients are not tuning parameters. The
  default for crash and crush of thin walls; it is the element of the
  crash-tube studies that motivated this solver.

The ``N`` points (1 to 15) are equally spaced from the bottom to the top
surface. Their weights follow the OpenRadioss rule by default (a stress
linear between two points: trapezoidal weights,
:func:`~crashproof.explicit.shell4.thickness_rule`); ``thickness_rule='simpson'``
of :class:`~crashproof.explicit.shell4.Shell4`,
:class:`~crashproof.explicit.shell4.ShellQEPH`,
:class:`~crashproof.explicit.shell3.Shell3` and
:class:`~crashproof.explicit.shell4fi.Shell4FI` gives the composite Simpson
weights of Abaqus' homogeneous shell sections (``N`` odd). Both integrate the
elastic resultants exactly; in plasticity Simpson weighs the inner points
more (the fully plastic moment of a rectangular section is exact with 5
Simpson points, 8 % low with 5 trapezoidal ones), and the steel-plate impact
of the Abaqus verification needs it to reproduce the plastic dissipation of
S4R (:doc:`explicit_verification`). The compiled blocks take the weights of
the block, so both rules run there too (up to 10 points for a homogeneous
section; blocks with 11-15 points stay torch blocks).

A section with all its points on the mid-surface (``N = 1``, or one ply with
``npt = 1``) is a membrane: its curvature modes have no stiffness and the
nodal rotations are held only by the transverse shear and, in
:class:`~crashproof.explicit.shell4.Shell4`, by the viscous rotational
hourglass control. The block warns at setup. Use at least two points through
the thickness for shells that bend, in particular for plies modelled as
separate shell layers (:doc:`explicit_constraints_contact`, stacked shells).
The work of the viscous hourglass forces of
:class:`~crashproof.explicit.shell4.Shell4` and
:class:`~crashproof.explicit.shell4.ShellQEPH` is booked with their
end-of-increment value (``hg_visc_energy='end'``, the default) or with the mean
of the two ends (``'trapezoid'``), which is the work they do in the discrete
energy balance; the motion is the same (torch and compiled). Both deck readers take it as
``hg_visc_energy`` (``--hg-visc-energy`` of ``verif/crash/run_rad.py``), and the run
folder has it in ``manifest.json`` (``solver``).
The elastic hourglass stiffness uses the undamaged modulus of the section
(as the material modulus of the OpenRadioss control); a deleted element keeps
its hourglass energy in ``ALLHG`` and ``ALLIE``. Scaling the hourglass
stiffness with the damage was tried and rejected: crushed ply elements then
collapse in the hourglass modes (``verif/crash/hourglass``).

The increment of a rigid rotation computed on the end configuration carries
a spurious strain of the order of the square of the rotation increment; the
``rotation_correction`` option of :class:`~crashproof.explicit.shell4.Shell4`
removes it exactly (``'full'``, the incremental Almansi strain) or as
OpenRadioss does (``'radioss'``), see :ref:`explicit-conventions`.

:class:`~crashproof.explicit.shell3.Shell3` is the three-node C0 triangle of
``/SH3N`` (``Ish3n`` 1, and 2 with the large-rotation correction): constant
membrane strain and curvature, the transverse shear of the linked
interpolation of Tessler and Hughes (1985). Use it only where triangles
cannot be avoided (mesh transitions, triggers): its constant-curvature
bending is stiff. Its time step is limited by the element's own highest
frequency for slender triangles.


Fully integrated shell
----------------------

:class:`~crashproof.explicit.shell4fi.Shell4FI` is the OpenRadioss
``Ishell 12`` (QBAT) as the Radioss Theory Manual describes it: a
degenerated shell with two by two Gauss points, the assumed transverse
shear strains of Dvorkin and Bathe (1984), a constant in-plane shear strain
(against the parasitic shear of in-plane bending) and corotational axes at
the Gauss points. It has no hourglass modes. It evaluates the material at
four points per layer instead of one and needs no hourglass check, so it suits
buckling-sensitive walls whose collapse load would otherwise depend on the
hourglass control, and coarse meshes in bending.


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
its stabilisation forces takes, as in Hex8R below, the effective shear
modulus of the material's increment, here the mean through the thickness
of the moduli of the points, each bounded by `[0.03\,G, G]`
(``hg_plastic='tangent'``, ``hg_min``; `G` exactly when no point is
inelastic, so elastic runs do not change). Failure criteria wrapped around
its material receive an element length (``charlen_source``): `V^{1/3}`
by default, the square root of the mid-surface area (``'area'``) or the
time-step length (``'timestep'``).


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


Cohesive elements
-----------------

:class:`~crashproof.explicit.cohesive.Cohesive8` is an eight-node cohesive
element of zero or finite thickness with two by two points and the bilinear
mixed-mode traction-separation law
:class:`~crashproof.explicit.cohesive.BilinearTractionSeparation`: quadratic
nominal-stress initiation, linear softening and the mixed-mode fracture
energy of Benzeggagh and Kenane (1996) or the power law, with the final
separation made energy-consistent for mixed mode. It corresponds to the
OpenRadioss cohesive brick (``/PROP/CONNECT`` with ``/MAT/LAW117``) and to
the Abaqus COH3D8 with QUADS initiation and BK energy evolution. Use it for
adhesive joints and delamination between layered shells or solid layers;
its time step comes from a Gershgorin bound of the element stiffness, so
very stiff penalties shorten the increment. Between stacked shell layers
with non-matching meshes, the same law is available as a cohesive contact
(:class:`~crashproof.explicit.cohesive_contact.CohesiveContact`, see
:doc:`explicit_constraints_contact`).


.. _explicit-compiled-solids:

Compiled solid blocks
---------------------

:mod:`~crashproof.explicit.fused_solid` gives compiled versions (C++ with
OpenMP on the CPU, CUDA on the GPU, one thread per element) of
:class:`~crashproof.explicit.hex8r.Hex8R`,
:class:`~crashproof.explicit.tshell.TShell8`,
:class:`~crashproof.explicit.tetpenta.Tet4` (element and average nodal
pressure), :class:`~crashproof.explicit.tetpenta.Tet10M`,
:class:`~crashproof.explicit.tetpenta.Penta6` and
:class:`~crashproof.explicit.cohesive.Cohesive8`, as
:mod:`~crashproof.explicit.fused_shell` does for the shells. The compiled
blocks (``FusedHex8R``, ``FusedTShell8``, ``FusedTet4``, ``FusedTet10M``,
``FusedPenta6``, ``FusedCohesive8``)
are subclasses of the torch blocks with the same parameters and state
attributes; only ``forces`` (and the time step on the current geometry) run in
the extension, so the solver, the output and the restart files see the same
blocks. Each element writes its nodal forces into its own rows of a work
array; a second loop adds them node by node in the order of the torch
``index_add_``, without atomic operations, so a run is reproducible on the
GPU as well. With every block, contact and rigid body compiled and only
fixed supports, the solver runs in its device-time mode (no host
synchronisation in the increment).

``fuse_model(model)`` (:func:`crashproof.explicit.fused_shell.fuse_model`)
switches the eligible shell and solid blocks in place before the solver is
created (``solids=False`` keeps the solids in torch); ``report=[]`` receives
one line per block that stays in torch, with the reason. Covered: all
options of the six blocks; the materials
:class:`~crashproof.explicit.hex8r.ElasticSolid`,
:class:`~crashproof.explicit.solid_materials.J2JohnsonCookSolid` and
:class:`~crashproof.explicit.tabulated.TabulatedJ2Solid` (Johnson-Cook or
tabulated hardening up to 16 curves, both pressure laws and return mappings,
all strain-rate options, failure strain and erosion), the Johnson-Cook solid
with adiabatic heating and thermal softening (``thermal``), and a
:class:`~crashproof.explicit.failure.FailureMaterial` around these J2 solids
with one :class:`~crashproof.explicit.ductile.DuctileDamage` criterion (the
Abaqus ductile, shear and Johnson-Cook initiation, up to three mechanisms,
displacement or energy evolution, linear or exponential, maximum or
multiplicative combination, maximum degradation, viscosity, deletion, the
``ALLDMD`` split and heating by the plastic part), the hyperelastic
or with the OpenRadioss criteria of :mod:`~crashproof.explicit.failure`
(:class:`~crashproof.explicit.failure.JohnsonCookFailure`,
:class:`~crashproof.explicit.failure.TabulatedFailure`,
:class:`~crashproof.explicit.failure.BiquadFailure`,
:class:`~crashproof.explicit.failure.CockcroftLathamFailure`, all their solid
options), up to six criteria in any mix with at most one ``DuctileDamage``
(stress of failed points by the largest ``ifail_so``, product of the
softening scales, deletion by the criteria with ``ifail_so = 1``); the hyperelastic
materials (not on ``TShell8``) with the deformation gradient of the block
and the time step on the bulk tangent `K_t(J)` and the tracked shear
modulus:
:class:`~crashproof.explicit.hyperelastic.PolynomialHyperelastic` with any
`C_{ij}` and `D_i` (Neo-Hooke, Mooney-Rivlin, full and reduced polynomial,
Yeoh; up to 10 terms and 6 `D_i`),
:class:`~crashproof.explicit.hyperelastic.OgdenHyperelastic` (up to 10
pairs, both volumetric forms; the principal stretches by Jacobi rotations
in the kernel where torch calls ``eigh``) and
:class:`~crashproof.explicit.hyperelastic.ArrudaBoyceHyperelastic`, each
alone, with the finite-strain Prony series
(:class:`~crashproof.explicit.hyperelastic.Viscoelastic`, up to 10 terms,
both ``moduli`` and both ``dissipation_form``) or with the Mullins effect
(:class:`~crashproof.explicit.hyperelastic.Mullins`); the linear Prony
series on :class:`~crashproof.explicit.hex8r.ElasticSolid` (Radioss
``/MAT/LAW34``) on all the solid blocks, its stress tensors rotated with
the Jaumann update as in torch; the bilinear
traction-separation law with BK or power-law mixed mode, damage, deletion
and ``ALLDMD``. On ``Hex8R``, ``Hex8RAxes`` and ``Tet4`` (``pressure='element'``) also
:class:`~crashproof.explicit.foam.TabulatedFoam` and
:class:`~crashproof.explicit.foam.Honeycomb` with all their options and the material axes that
``Hex8RAxes`` binds, in instances of their own (``csrc/fex_solid_foam.h``;
``verif/crash/fused/check_foam.py``). The average nodal pressure of ``Tet4`` runs in three passes
(elements up to the material pressure; the volume-weighted pressure summed
at each node in a fixed order; the elements with the averaged pressure), so
it is reproducible as well. Not covered (the block stays in torch):
``FLDFailure`` on solids (a shell criterion; on the compiled shells it is
covered, :doc:`explicit_materials`), FailureMaterials with two
``DuctileDamage`` criteria or more than six criteria, foams and honeycombs on
``TShell8``, ``Tet10M``, ``Penta6`` and ``Tet4`` with the nodal pressure, hyperelastic materials
beyond the term limits above, a FailureMaterial on a hyperelastic material or a foam,
and materials or hardening laws with attributes the compiled
path does not know (options added after it).

The kernels are line-by-line ports of the torch blocks. Single elements
agree with the torch blocks to 1e-14 over whole runs, and one increment from
the same state to 1e-15 to 1e-11. The largest one-increment differences are
those of the ``'radioss'`` pressure of the J2 solids, `K(e^{-\varepsilon_v}
- 1)`, which loses digits at small volumetric strains (a one-ulp difference
of ``exp`` grows by `1/\varepsilon_v`; with ``pressure = 'hypo'`` the
difference is 6e-15). The histories of models that yield, soften or crack
differ more, at the level of two torch runs whose coordinates differ by
1e-15 (the table in :doc:`explicit_verification`). The hyperelastic blocks
were the extreme case while their time step used the secant bulk modulus of
the last increment, `\hat K = \Delta\sigma_m / \Delta\varepsilon_v`: two torch
runs differed by up to 0.45 in the time step of a 27-element ``Tet10M``
block. With the closed-form bulk tangent `K_t(J)` (:doc:`explicit_materials`)
torch against torch with a 1e-15 perturbation is 4e-14 to 1e-11 for single
elements and blocks and 9e-7 / 4e-5 for the two rubber cantilevers (time step,
from the tracked shear modulus), and the compiled blocks agree with torch to
4e-14 to 2e-11 (cantilevers 1e-7, 6e-7). Times per increment on a
MIG slice of an A100 (1g.10gb), bonded plates of J2 hexahedra with a
cohesive interface, reproducible sums on: 18,000 elements 22.7 ms (torch),
1.65 ms (compiled), 1.20 ms (compiled, device-time mode); 50,000 elements
53.7, 3.10 and 2.70 ms (``verif/crash/fused/check_solid.py --timing``).
On four CPU threads (hpc12) the same models take 96.8 and 38.6 ms (18,000
elements) and 205 and 97.6 ms (50,000 elements), torch and compiled
(speed-ups 2.5 and 2.1). Per block on one CPU thread the compiled
``Tet4`` (nodal pressure), ``Tet10M`` and ``Penta6`` are 7 to 10 times faster
than torch and ``Hex8R`` about 2 times; on an A100 MIG slice 11 to 28 times
(``verif/crash/fused/time_more.py``, the table in
:doc:`explicit_verification`).

Re-timed after the state arrays per point grew from 4 to 40 and then 120
entries (``MAXSVS``, for the failure criteria and the Prony series), with the
same tree built with ``MAXSVS = 4`` as reference: the bonded plates take
1.78 / 1.31 ms (compiled / device time, 18,000 elements) and 3.36 / 2.97 ms
(50,000) on the A100 slice against 1.77 / 1.30 and 3.33 / 2.95 ms with 4
entries (within 1 %), and on one CPU thread 110 and 299 ms against 113 and
301 ms; the larger arrays cost nothing measurable (logs
``gpu_more2_2204855.txt``, ``plate_cpu_1075025.txt``).

A mixed model of a whole increment (``verif/crash/fused/time_mixed.py``: a
J2 Hex8R base block, a J2 Shell4 tube tied to it, a shell cap tied to the
tube with rotational coupling, an elastic Hex8R impactor in TYPE25 contact
with the shells, plastic flow and contact during the timed increments) takes
on the A100 slice, 14,700 elements: 49.4 ms (torch), 5.75 ms (compiled
blocks and contact, torch ties), 2.93 ms (all compiled), 2.36 ms (device
time), 1.67 ms (CUDA graphs), a speed-up of 30; 84,400 elements: 116, 9.4,
6.4, 5.8 and 5.6 ms over increments 150 to 350. All times, by model, device
and mode, are in :doc:`performance`. The graphs are captured once, in the
second increment, and again only when a contact buffer has to grow. They copy
the state they rebind back after each replay with one batched copy per data
type; the device-time phases update the nodal state in place, and so does
:class:`~crashproof.explicit.fused_contact.FusedType25` with its contact
force, displacement and stiffness of the last increment, so few tensors
are rebound. The compiled tie
(:class:`~crashproof.explicit.fused_tied.FusedTiedType2`) halves the time of
the compiled model with torch ties and makes the device-time mode possible.


Beams, springs and joints
-------------------------

* :class:`~crashproof.explicit.beam.Beam`: two-node resultant beam
  (``/PROP/BEAM`` type 3), corotational in the manner of Belytschko, Schwer
  and Klein (1977), Timoshenko shear, elastic or Johnson-Cook plasticity in
  the force and moment resultants (global plasticity), with the strain-rate
  term. For frames, stiffeners and reduced models.
* :class:`~crashproof.explicit.fibre_beam.FibreBeam`: the same kinematics with
  the section integrated over points (``/PROP/TYPE18``, Abaqus ``B31`` and
  ``PIPE31`` with ``*BEAM SECTION``), see below.
* :class:`~crashproof.explicit.truss.Truss`: two-node bar (``/PROP/TRUSS``,
  Abaqus ``T3D2``), axial stress only, any hardening law of the shells with its
  rate term, area constant, following Poisson's ratio or of constant volume, a gap
  before it takes compression, removal at a plastic strain or at a strain
  in tension or compression. It adds no rotations.
* :class:`~crashproof.explicit.spring.Spring4` (``/PROP/SPRING``, axial) and
  :class:`~crashproof.explicit.spring.Spring13` (``/PROP/SPR_BEAM``, six
  uncoupled laws in a corotational frame), each degree of freedom with a
  :class:`~crashproof.explicit.spring.SpringLaw`: linear, or a curve with the
  OpenRadioss hardening flags, rate factors and failure. For connectors,
  bolts and lumped devices. With zero mass a ``Spring4`` is massless (Abaqus
  ``SPRINGA``/``DASHPOTA``, OpenRadioss ``/PROP/SPRING`` with mass 0), and
  so is a ``Spring13`` with zero mass and zero inertia; the time step is
  that of the relative coordinate of the nodes it connects,
  :func:`~crashproof.explicit.spring.massless_dt` (as for the massless
  fasteners), for ``Spring13`` the smaller of the translational bound (nodal
  masses) and the rotational one (nodal rotary inertias, rotational
  stiffness plus `L^2` times the shear stiffness).
* :class:`~crashproof.explicit.joints.KJoint2` (``/PROP/KJOINT2``): penalty
  joints between two nodes, usually of two rigid bodies: spherical,
  revolute, cylindrical, planar, translational, Oldham, fixed and free
  (the universal joint is not implemented).

These are all element blocks, so the rigid bodies that own their nodes
collect their forces like any other element force.

**Integrated beam.** The strains of a point `(y, z)` of the section follow from
the generalized strains of the element at its middle:

.. math::

    \varepsilon = \varepsilon_0 + z\,\kappa_y - y\,\kappa_z, \qquad
    \gamma_{xy} = \gamma_y - z\,\kappa_x, \qquad
    \gamma_{xz} = \gamma_z + y\,\kappa_x

(the terms `-z` and `y` of the twist give way to the Saint-Venant shear field
of the section where :mod:`~crashproof.explicit.beam_sections` knows it). Each
point has one normal stress and the shear stresses with the yield condition
`\sigma^2 + 3\tau^2 = \sigma_y^2(\varepsilon_p, \dot\varepsilon_p)`; the
other stresses are zero. ``flow='associated'`` solves the return mapping of
this condition, ``'radial'`` scales the trial stresses (the choice for OpenRadioss decks).
A point that reaches the failure strain of its material drops out, and the
element is removed when the failed fraction of the area exceeds
``fail_fraction``. The sections come from
:func:`~crashproof.explicit.beam_sections.abaqus_section`,
:func:`~crashproof.explicit.beam_sections.radioss_section` or
:func:`~crashproof.explicit.beam_sections.points_section`; centroid and shear centre may
lie off the line of the nodes. ``shear='elastic'`` keeps the transverse shear
forces elastic and out of the yield condition, as Abaqus does, and
``twist_axial`` adds the axial strain `(y^2+z^2)\kappa_x^2/2` of large twist.
Warping of open sections is free (no warping degree of freedom, so no ``B31OS``).
A plastic hinge spreads over one element: its length sets the curvature, as in any
beam with one integration station.


Choosing an element
-------------------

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
      - ply angles, ply materials, see :doc:`explicit_materials`
    * - thick walls, through-thickness stress
      - :class:`~crashproof.explicit.tshell.TShell8`
      - translations only; ``N`` points through the thickness
    * - cores, fillers, impactors
      - :class:`~crashproof.explicit.hex8r.Hex8R`
      - physical stabilisation for bending
    * - free-meshed solids, impact targets
      - :class:`~crashproof.explicit.tetpenta.Tet10M`
      - positive masses, no hourglass; step about 0.64 of ``Tet4``
    * - tetrahedral meshes, coarse or cheap
      - :class:`~crashproof.explicit.tetpenta.Tet4`
      - stiff in bending; ``pressure='nodal'`` near incompressibility
    * - wedge fillers in brick meshes
      - :class:`~crashproof.explicit.tetpenta.Penta6`
      - six points, mean dilatation
    * - adhesive joints, delamination
      - :class:`~crashproof.explicit.cohesive.Cohesive8`
      - fracture energies in force per length
    * - thin-walled or solid profiles that form plastic hinges or break
      - :class:`~crashproof.explicit.fibre_beam.FibreBeam`
      - yield and failure per section point; the section keeps its shape (no local buckling)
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

**Time-step deletion of the four-node shells** (off by default).
:func:`~crashproof.explicit.shell4.set_dt_delete` gives the ``Shell4`` and
``ShellQEPH`` blocks (torch and compiled) a threshold `\Delta t_{del} =
\max(\Delta t_{abs}, r \min_e \Delta t^0_e)`: a live element whose time step
on the current geometry (before the safety factor) falls below it is deleted
at the end of the increment and no longer limits the time step. It is the
distortion-based deletion of Abaqus/Explicit on the stable time increment
(``*SECTION CONTROLS, DELETE DISTORTED ELEMENT``) and the minimum shell time
step with deletion of OpenRadioss (``/DT/SHELL/DEL``, Radioss Reference
Guide). By default the ratio applies to the smallest initial time step of
the block; with ``per_element=True`` each element is compared with its own
initial time step, `\Delta t_{del,e} = \max(\Delta t_{abs}, r\,\Delta
t^0_e)`, as Abaqus does: its deletion criteria are "the ratio of the
deletion measure over the original value of the element" (Abaqus Analysis
User's Guide 2021, "Controlling distortion-based element deletion in
Abaqus/Explicit"; the first data line of ``DELETE DISTORTED ELEMENT`` is the
stable time increment ratio). ``Shell3`` and ``Shell4FI`` (torch) carry both
variants and the time step on the damaged moduli
(:func:`~crashproof.explicit.shell4.set_dt_damaged`, see
:doc:`explicit_materials`). Both manuals warn that it can
remove elements that carry load; it is meant for elements that have lost
their stiffness, e.g. crushed composite shells (:doc:`explicit_materials`).


References
----------

- Belytschko, T., Lin, J. I. and Tsay, C.-S. (1984). Explicit algorithms
  for the nonlinear dynamics of shells. Computer Methods in Applied
  Mechanics and Engineering, 42(2), 225-251.
  https://doi.org/10.1016/0045-7825(84)90026-4
- Belytschko, T. and Tsay, C.-S. (1983). A stabilization procedure for the
  quadrilateral plate element with one-point quadrature. International
  Journal for Numerical Methods in Engineering, 19(3), 405-419.
  https://doi.org/10.1002/nme.1620190308
- Zeng, Q. and Combescure, A. (1998). A new one-point quadrature, general
  non-linear quadrilateral shell element with physical stabilization.
  International Journal for Numerical Methods in Engineering, 42(7),
  1307-1338.
- Belytschko, T. and Leviathan, I. (1994). Physical stabilization of the
  4-node shell element with one point quadrature. Computer Methods in
  Applied Mechanics and Engineering, 113(3-4), 321-350.
  https://doi.org/10.1016/0045-7825(94)90052-3
- Tessler, A. and Hughes, T. J. R. (1985). A three-node Mindlin plate
  element with improved transverse shear. Computer Methods in Applied
  Mechanics and Engineering, 50(1), 71-101.
  https://doi.org/10.1016/0045-7825(85)90114-8
- Dvorkin, E. N. and Bathe, K.-J. (1984). A continuum mechanics based
  four-node shell element for general non-linear analysis. Engineering
  Computations, 1(1), 77-88. https://doi.org/10.1108/eb023562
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
- Benzeggagh, M. L. and Kenane, M. (1996). Measurement of mixed-mode
  delamination fracture toughness of unidirectional glass/epoxy composites
  with mixed-mode bending apparatus. Composites Science and Technology,
  56(4), 439-449. https://doi.org/10.1016/0266-3538(96)00005-x
- Belytschko, T., Schwer, L. and Klein, M. J. (1977). Large displacement,
  transient analysis of space frames. International Journal for Numerical
  Methods in Engineering, 11(1), 65-84.
  https://doi.org/10.1002/nme.1620110108
