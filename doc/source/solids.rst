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


.. _c3d8r-hourglass:

Hourglass control of C3D8R
~~~~~~~~~~~~~~~~~~~~~~~~~~

Blocks of C3D8R from Abaqus decks have the control of Abaqus/Explicit 2021 (:mod:`crashproof.explicit.c3d8r_hourglass`). The Elements Guide of Abaqus (Section controls) names the controls and says that the default is a
stiffness that relaxes, and that ``ENHANCED`` uses the coefficients of an assumed strain; the numbers and the behaviour in plastic flow are not documented. They were measured with single bricks whose nodes all
move as prescribed. All of the following is observed:

- ``RELAX STIFFNESS`` (default) and ``STIFFNESS``: one stiffness for all twelve patterns, `G \sum_I |\boldsymbol b_I|^2 / (120 V)` on `\boldsymbol\gamma\cdot\Delta\boldsymbol u`. A tenth of the default stays, the rest relaxes with the number of
  the increments, `e^{-n/1000}`. The former control of crashproof was 3.5 times as stiff on a cube and did not relax.
- ``ENHANCED``: the elastic stiffness of the assumed strain element in the natural axes of the element, as ``'physical'``, but softer for the trilinear patterns.
- During plastic flow the increments of the stiffness are multiplied by a factor that follows the flow with a delay of some increments: down to 0.1 for the first two, to the hardening slope over Young's modulus, at least 0.02, for ``ENHANCED``.
- The work of each of the twelve forces never becomes negative: a force that would give back more than it took is reset. Without this rule coarse meshes gain energy and fail.
  It acts in elastic elements as well: a cantilever with one ``ENHANCED`` brick through its depth is 9 % stiffer than beam theory, in Abaqus and here.

**Increments.** ``RELAX STIFFNESS`` relaxes with the number of the increments, not with the time. Two runs of one deck with increments of different length differ: a folding strip with two bricks over the thickness
took 11 % less energy with 2.4 times as many increments. This is a property of the control of Abaqus; ``ENHANCED`` and ``STIFFNESS`` do not have it.

.. code-block:: python

    from crashproof.explicit.hex8r import Hex8R
    block = Hex8R(conn, material, hourglass='enhanced')        # the default of a model made by hand is 'viscous'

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
stabilisation is not scaled as in OpenRadioss, whose manuals do not give the
factors (:ref:`explicit-not-supported`). In plasticity the increment of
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


.. _c3d10m:

The element C3D10M
~~~~~~~~~~~~~~~~~~

:class:`~crashproof.explicit.c3d10m.C3D10M` is the modified ten-node tetrahedron of Abaqus/Explicit, whose formulation is not published. Unit displacements of single elements show what it is: four hexahedral quarters, each with a corner,
three mid-edge nodes, the centres of three faces and an internal node, and with one point that has the mean gradient of the quarter. The centre of a face is `\tfrac25` of the sum of its mid-edge nodes minus
`\tfrac1{15}` of the sum of its corners. The internal node is free and has 5/64 of the mass. Only the trilinear pattern of a quarter needs an hourglass stiffness, which is small.

The reader adds the internal nodes after those of the deck. In a model made by hand:

.. code-block:: python

    from crashproof.explicit.c3d10m import C3D10M, add_internal_nodes
    block = C3D10M(conn, material)                             # conn: ten nodes per element
    X, parents = add_internal_nodes([block], X)                # before the CrashModel is made

``Tet10M`` has the internal node too, but fixed to the mean of the mid-edge nodes, which makes it 27 to 54 % stiffer in folding strips with two and one elements over the thickness. :func:`~crashproof.explicit.global_step.set_global_step` does not
take C3D10M.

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

.. _closer-time-step:

Closer bound of the time step
-----------------------------

The increment of an explicit analysis must stay below `2/\omega_{max}` of the mesh, and the largest frequency of a mesh is at most that of its worst
element taken alone. The standard steps bound the frequency of the element by a Cauchy-Schwarz sum, which is simple and too careful: by 1.2 for a tetrahedron of a
regular mesh and by 2 for a ten-node tetrahedron. With ``dt_bound = 'element'`` (:mod:`crashproof.explicit.step_bound`; the default of ``Tet10M`` and ``C3D10M``, off for the others) a block takes

- ``Hex8R`` and ``Tet4``: the exact frequency of the element, the largest root of a cubic in the invariants of `\sum_I \boldsymbol b_I \boldsymbol b_I^T`;
- ``Tet10M`` and ``Penta6``: a bound from the matrices of the divergence and of the gradient at the points, 5 % above the exact one or less for good shapes;
- for all of them the bulk viscosity, and for ``Hex8R`` the hourglass control, which the standard step leaves out;
- layered shells (``Shell4``, ``Shell4FI``, ``Shell3``): the frequency of the element with its section turned to the ply angles.

.. code-block:: python

    from crashproof.explicit.step_bound import set_step_bound

    model = model_from_abaqus('drop.inp')
    set_step_bound(model)                # before the blocks are compiled and the solver is made
    solver = CrashSolver(model)

**Default of** ``Tet10M``. Its closer bound is a proved one and saves the most, so it is on (``dt_bound = 'auto'``) wherever every stiffness of the model is in the bound or added to it, see
:func:`~crashproof.explicit.step_bound.settle_bounds`. It is as stable but not as accurate in time: the error of the central differences grows with the square of the increment. A freely vibrating elastic bar had 0.13 % error in its displacements with the standard step and has
0.43 % with this one; the crushed tube below does not change. dt_factor or the standard step bring the accuracy back where vibrations matter. The standard step stays with other materials, the nodal time step, selective mass scaling, cohesive elements, springs or fasteners in the model, and ties by penalty;
``set_step_bound(model, 'standard')`` brings it back everywhere. A decomposed run in device time with contacts cannot add their stiffness and says so.

The longer increment has its price in each increment; :ref:`performance-cpu-abaqus` has the times. It pays for ``Tet10M`` and laminates and hardly for ``Hex8R``.

Why the frequency of one element is enough, also with damping, and what the bound leaves to the safety factor of the solver, is shown at
:func:`~crashproof.explicit.step_bound.step`; the bounds themselves at :func:`~crashproof.explicit.step_bound.one_point`,
:func:`~crashproof.explicit.step_bound.point_solid`, :func:`~crashproof.explicit.step_bound.hexahedron` and :func:`~crashproof.explicit.step_bound.laminate_factor`.

**Contact.** The solver takes the smaller one of the steps of elements and contacts. That is not a bound: a node that a spring and its
elements each drive at their own limit needs a step `\sqrt 2` times shorter. The careful standard steps have hidden it. With the option the stiffnesses are added,
`\Delta t = (\Delta t_e^{-2} + \Delta t_c^{-2})^{-1/2}`. Springs of penalty ties are not counted.

**What keeps the standard step.** Hyperelastic, viscoelastic, foam and tabulated materials, solid-shells, shells of one material, and ``ShellQEPH``: with its physical hourglass stiffness
and damping the critical step of a square quasi-isotropic element is 10 % shorter than the one-point frequency says. The option is refused together with the nodal time step, selective mass scaling and
the damaged time step of plies.

**The standard step of layered shells is not a bound of the element either.** For one elongated unidirectional ``Shell4`` it is up to 1.18 times the critical step of the element alone (whole stiffness and damping,
25 random shapes). The factor 0.9 of the solver and the neighbours of the element cover part of it.

The step of the whole mesh gains more: :ref:`global-time-step`.


.. _global-time-step:

Increment from the assembled mesh
---------------------------------

The neighbours of an element hinder the shape in which it would vibrate fastest, so the largest frequency of a mesh is lower than that of its worst element. For a block of
equal cubes the assembled mesh allows 1.36 times the increment of one element alone, and 1.76 times with one thin layer in it. The option :mod:`crashproof.explicit.global_step`,
off by default, takes this increment for ``Hex8R``, ``Tet4``, ``Tet10M`` and ``Penta6`` with elastic or Johnson-Cook J2 points, also with a failure model:

.. code-block:: python

    from crashproof.explicit.global_step import set_global_step

    model = model_from_abaqus('drop.inp')
    set_global_step(model)               # before the blocks are compiled and the solver is made
    solver = CrashSolver(model)
    solver.run()
    print(solver.global_step.estimates, 'estimates with', solver.global_step.products, 'products')

**How it works.** Every 200 increments, and earlier when the mesh has deformed enough, a Lanczos iteration finds the largest eigenvalue of
`\boldsymbol M^{-1}\boldsymbol A(\Delta t)`, in which `\boldsymbol A` holds the elastic stiffness, the bulk viscosity and the hourglass control at the increment itself. It takes 15 to 30 products
with the matrix, which the compiled blocks apply without assembling it. Between two estimates a bound of the growth, evaluated every 10 increments, shortens the increment.
:class:`~crashproof.explicit.global_step.GlobalStep` has the equations and what is proved and what is not.

**What it must not miss.**

- *Plastic flow and damage* soften the material: the elastic constants are the upper bound. The stiffer compressed state of the logarithmic pressure law is followed.
- *Deleted elements* leave their mass at the nodes, and the frequency falls.
- *Contacts* add their stiffness before they touch. Without that a cube falling on a block gained 15 % of its energy at the first touch, now 3 to 4 %, as with element steps.
- *Cohesive elements, fasteners and springs without mass* add their stiffness. With the smaller one of the two steps instead, two blocks joined by a stiff layer gained a thousand times their energy.
- *Shells and other blocks with mass* keep their element steps, and the smallest step counts. In a model of thin shells and coarse solids the option gains nothing.

**What is left to the safety factor** (``dt_factor``, 0.9 by default; keep it): the estimate itself, which approaches the eigenvalue from below. A margin of 2 % covers the largest error of 940 random starts, 1.8 %. Also the stress
part of the tangent stiffness and the springs of penalty ties, as for the element steps.

**Large crushes with contact.** ``verif/crash/global_step/crush.py``, general contact with friction 0.2, compared with the element steps and with Abaqus/Explicit 2021 in double precision. The eigenvalue is
that of `\boldsymbol M^{-1}\boldsymbol A` at the increment before the safety factor, iterated to convergence at 41 times of the run; up to 1 the elements are stable without the factor.

.. list-table::
    :header-rows: 1
    :widths: 30 14 16 14 26

    * - Case
      - Increments, element / mesh
      - Internal energy, J, element / mesh / Abaqus
      - Largest eigenvalue, element / mesh
      - Displacements of all nodes, mm rms, mesh and Abaqus from the element steps
    * - Tube of 57,600 ``C3D8R``, 100 mm long, pushed by 60 mm
      - 62,320 / 56,308
      - 17,322 / 17,322 / 19,069
      - 0.67 / 0.98
      - 0.007, 0.73 (largest 61)
    * - Block that hits and slides on another, 150 m/s
      - 2188 / 1593
      - 1087 / 1087 / 1071
      - 0.43 / 0.98
      - 0.009, 0.10 (largest 14)
    * - Block through a plate, 785 and 786 elements deleted
      - 2161 / 1670
      - 742.4 / 741.4 / 734.4
      - 0.38 / 0.98
      - 0.74, 1.2 (largest 80)
    * - Tube of ``C3D10M``, 60 mm long, pushed by 40 mm
      - 68,662 / 40,701
      - 13,365 / 13,364 / 12,021
      - 0.24 / 0.98
      - 0.002, 1.0 (largest 41)

The energy balance closes as well as with element steps (3e-4 of the energy in the impacts, 1e-6 in the tubes). The forces of the tubes are the same to 0.1 kN of 300. The table was made before
crashproof had the elements of Abaqus (bricks with the ``'physical'`` control and ``Tet10M``), and the difference to Abaqus in it came from them. With the hourglass controls of C3D8R (:ref:`c3d8r-hourglass`) and with :ref:`C3D10M <c3d10m>` the same tubes take
19,136 and 12,039 J with element steps, 0.35 and 0.15 % from Abaqus.

``attack.py`` tries to break the option on 21 small models: factor 1, 100 to 500 m/s, thin layers, distorted cells, five times the bulk viscosity, turning bodies, a soft body, estimates only every 1000 increments. None became unstable; the largest eigenvalue was
0.986. It found one fault, repaired since: bodies that nearly touch at the start met in an increment that did not know the contact, and gained up to 1 % of energy.

**Why it is off by default.** It is stable, but contact takes most of the gain. Once surfaces lie on each other the stiffness of the pairs, not that of the elements, sets the increment, and the tube of bricks saves only 10 % of its increments and no time.
The plate takes 23 % fewer increments and 1.8 times as long (22 s for 12 s on 8 threads), the impact 27 % fewer and 9 s for 8 s: each increment costs more with the option.
Use it where the solids set the increment and little is in contact, most of all with thin layers or a few small elements, where it took 0.35 to 0.6 of the increments. In blocks without contact it saved 20 to 36 % of the
time on one thread; on 8 threads the result lay between 7 % more and 25 % less (:ref:`performance-cpu-abaqus`).

The option is refused with the nodal time step, with mass scaling to an increment, in batches and in decomposed runs. The device-time mode of CUDA is off with it. Its sums depend in the last digit on the number of
threads, so two runs agree to the bit only with the same number.

Abaqus/Explicit does the same by default: it starts with element estimates and changes to a global estimate of the largest frequency, from the current dilatational wave speed, once that is accurate
enough; it is not used, among others, with material damping, dashpots, thick shells or adaptive meshing (Abaqus 2021, Analysis Guide, *Explicit dynamic analysis*).


.. _solid-speed:

What a solid element costs
--------------------------

Nanoseconds per element for one whole increment, before and after every solid went into the vector loops. Blocks of 46,656 bricks, or about as many other cells (7,986 ten-node
tetrahedra), stretched by their ends. Two Xeon Gold 5218, double precision, medians of three repetitions on free cores of one socket; most of them within 3 % before
and within 10 % after, when the node had more load. ``verif/crash/solid_speed/features.py`` repeats the table for these and 20 more combinations.

.. list-table:: 1 thread, before / after
    :header-rows: 1
    :widths: 28 18 18 18 18

    * - Element
      - elastic
      - Johnson-Cook
      - tabulated hardening
      - Johnson-Cook with failure
    * - ``Hex8R``, Abaqus settings (C3D8R)
      - 448 / 329
      - 557 / 409
      - 2158 / 388
      - 2470 / 525
    * - ``Hex8R``, Radioss Isolid 24
      - 1418 / 341
      - 1808 / 406
      - 1633 / 404
      - 1928 / 552
    * - ``Tet4``
      - 103 / 87
      - 199 / 148
      - 380 / 129
      - 667 / 371
    * - ``Tet10M``
      - 759 / 757
      - 1189 / 1040
      - 3906 / 912
      - 5309 / 1686
    * - ``Penta6``
      - 1813 / 493
      - 3236 / 769
      - 2162 / 631
      - --
    * - ``TShell8``, 3 points
      - 2986 / 426
      - 3753 / 541
      - 3205 / 495
      - --

.. list-table:: 8 threads, before / after
    :header-rows: 1
    :widths: 28 18 18 18 18

    * - Element
      - elastic
      - Johnson-Cook
      - tabulated hardening
      - Johnson-Cook with failure
    * - ``Hex8R``, Abaqus settings (C3D8R)
      - 68 / 49
      - 82 / 59
      - 312 / 56
      - 356 / 88
    * - ``Hex8R``, Radioss Isolid 24
      - 208 / 51
      - 260 / 60
      - 237 / 58
      - 276 / 91
    * - ``Tet4``
      - 20 / 15
      - 32 / 23
      - 52 / 21
      - 92 / 52
    * - ``Tet10M``
      - 130 / 134
      - 174 / 164
      - 518 / 154
      - 659 / 245
    * - ``Penta6``
      - 252 / 68
      - 436 / 114
      - 301 / 98
      - --
    * - ``TShell8``, 3 points
      - 423 / 66
      - 520 / 90
      - 456 / 81
      - --

Whole runs of four decks of ``verif/crash/cpu_abaqus`` (elastic bricks; plastic bricks, tetrahedra and ten-node tetrahedra), 8 threads, seconds, medians of three with a spread of up to 14 %. The internal energies agree to 1e-5 or better in the plastic decks, and to 3e-3 in the elastic one, which vibrates:

.. list-table::
    :header-rows: 1
    :widths: 24 19 19 19 19

    * - Deck
      - before
      - after
      - with ``set_step_bound``
      - with ``set_global_step``
    * - ``hex_el``
      - 4.15
      - 2.32
      - 2.68
      - 1.91
    * - ``hex_pl``
      - 8.32
      - 5.01
      - 5.17
      - 3.75
    * - ``tet_pl``
      - 2.86
      - 1.79
      - 1.78
      - 1.31
    * - ``tet10_pl``
      - 4.21
      - 3.36
      - 2.39
      - 1.66

Three things made the solids slow. Settings and materials outside the vector loops cost up to seven times as much. The time step built the geometry of the element a second time. And after some of the vector loops
the upper halves of the registers stayed in use, which slowed the code that follows them, up to five times.
