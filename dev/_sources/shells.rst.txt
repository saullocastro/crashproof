Shells
======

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
in plane stress (:doc:`metals`, :doc:`composites`). One point in the plane leaves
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
separate shell layers (:doc:`cohesive_zone`).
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

:class:`~crashproof.explicit.shell3.Shell3`, which needs the default ``dtype=torch.float64`` of the solver and refuses ``float32`` in the set-up, is the three-node C0 triangle of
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
hourglass control, and coarse meshes in bending. With elastic and J2 materials it runs compiled, at 0.3 to 1.5 times
the cost of ``ShellQEPH`` (:ref:`times of the compiled version <compiled-shell4fi>`).

.. _shell4fi-abaqus-shear:

**Transverse shear and rotary inertia as in Abaqus/Explicit.** :class:`~crashproof.explicit.shell4fi.Shell4FI` interpolates the transverse shear between the sides. The S4 of Abaqus/Explicit takes the value of the centre and
adds a soft hourglass part, and its nodes have more rotary inertia. ``shear_field='centre'`` and ``rotary='scaled'`` give both; the reader of Abaqus decks sets them for S4, all others keep the old ones. One element of 12 x 12 x 1 mm,
strain energy for given deformations in microjoule (``verif/crash/shell_s4/element.py``):

.. list-table::
    :header-rows: 1
    :widths: 46 18 18 18

    * - Deformation
      - Abaqus S4
      - ``'centre'``
      - ``'assumed'``
    * - bending; twist
      - 1384.6; 1940
      - 1384.6; 1939.9
      - the same
    * - constant shear
      - 4828.7
      - 4846.2
      - 4846.2
    * - hourglass of the deflection
      - 1609.6
      - 1615.4
      - 3230.8
    * - shear of two sides against each other
      - 417.5
      - 418.9
      - 1628.8
    * - rotary inertia over the mass, mm\ :sup:`2`
      - 21.00
      - 21.00
      - 12.08

The rest of 0.4 % is a slenderness factor of Abaqus, which only ``kinematics='s4'`` has. The rotary inertia is `m (A/12 + R\,t^2/12)`. The Abaqus 2021 Theory Guide documents the shear field and `R` ("Finite-strain shell element formulation");
the part `A/12` is only observed, in 13 shapes. A free plate that twists has a half period of 89.5 us in both codes (79.3 before), and the middle node of a clamped plate 6.97 against 6.98 us (6.52). An elastic column that buckles
follows the kinetic energy of its snaps within 5 % up to 2 ms (20 % before). The element time step does not change. S4R has the same rotary inertia in Abaqus. S3R has `m (A/12 + R\,t^2/12)` with the shortest side as `L` in `R`,
observed in five shapes, and a third of the mass at each node; the reader sets the masses (``lumping='equal'``), the rotary inertia of Shell3 stays `m (2A/9 + t^2/12)`, up to 1.9 times as much; :class:`~crashproof.explicit.shell3.Shell3` is not changed, and :class:`~crashproof.explicit.shell4.Shell4` has the rotary inertia of S4R with ``rotary='scaled'``.

.. _shell4fi-s4:

Kinematics of S4
~~~~~~~~~~~~~~~~

With the two options above an aluminium column that folds still took 1.1 % more plastic work than in Abaqus/Explicit. The rest was in the strains. ``kinematics='s4'``, which the reader of Abaqus decks takes for S4, has the
strains of that element (:mod:`crashproof.explicit.s4_kinematics`, with the equations and what of them is documented). Four things differ from the default:

- In-plane bending. S4 adds a lateral strain of 0.29 times the bending strain, whatever Poisson's ratio is, and softens the mode on skew and tapered elements. Without it a square is `1/(1 - \nu^2)`, 12 %, too stiff.
- Curvature comes from the rotations alone. On a warped element the default couples it with the membrane.
- Transverse shear is measured between each side and a director that turns with the nodes, on the initial thickness.
- The axes of a point follow the polar decomposition, and the membrane strain is logarithmic also within an increment.

One element whose nodes follow a given motion, largest error of the nodal forces and moments against Abaqus (``verif/crash/shell_s4/given_motion.py``):

.. list-table::
    :header-rows: 1

    * - motion
      - default with ``shear_field='centre'``
      - ``'s4'``
    * - stretch, shear, biaxial, bending, drill (1 to 2 % strain)
      - below 1e-4
      - below 1e-4
    * - in-plane bending; on a skew element
      - 0.12; 0.69
      - 0.0035; 0.002
    * - twist
      - 0.022
      - 0.0014
    * - transverse shear; after 20 % stretch
      - 0.020; 0.26
      - 1e-7; 4e-4
    * - bending of a warped element
      - 0.31
      - 1e-8
    * - twist of a skew element
      - 0.20
      - 0.067
    * - in-plane bending of a warped element
      - 0.16
      - 0.050
    * - bending, then rotation by a finite angle
      - 8e-5
      - 0.005
    * - patch of four elements, one node moved in the plane, one out of it (``patch.py``): twist; in-plane bending
      - 0.20; 0.071
      - 0.017; 0.002
    * - ten elements of the folding column, their real motion: plastic strain
      - 0.4 to 2.9 %
      - below 0.1 %

.. list-table:: Plastic work of the column after 3 ms, J
    :header-rows: 1

    * - variant
      - default
      - ``'s4'``
      - Abaqus
    * - as it is
      - 1343.7
      - 1328.5
      - 1328.8
    * - nine variants of thickness points, density, hardening, viscosity, Poisson's ratio
      - +0.9 to +4.2 %
      - -0.2 to 0.0 %
      -

Left out: a term of the transverse shear on quadrilaterals that are neither parallelograms nor symmetric trapezoids, whose coefficients the manual does not give (up to 2.5 % of the shear forces on moderately distorted elements).
Not explained either: twist on skew, in-plane bending on warped elements, the rotation after bending, and the nodal moments of the patch, up to 8 % off in bending. The compiled element takes 1.7 % more time per increment than with the default.
The notebook :doc:`notebooks/ex_s4_given_motion` runs the comparison.

.. _shell4fi-drill:

**Drill rotations of folding walls.** A shell has no stiffness against a rotation of a node about its normal unless the element adds one.
Where a wall folds this choice is not small: at a corner the rotation of a node about the edge of one wall is a drill rotation of the wall
beside it. ``drilling=1.`` with ``drill_model='nodal'`` adds the penalty that the Abaqus 2021 Theory Guide gives for its shells of finite
strain (sections on S4 and S4R): an elastic moment at each node against the difference between its rotation and that of the element. The reader of Abaqus
decks takes it for S4, with the factor of ``*SECTION CONTROLS``. Folding of a square tube and an open channel (50 x 50 x 120 mm, 1.2 mm, elements of 4 mm, crushed by 60 mm at 10 m/s, with
``verif/crash/shell4/drill_fold.py``; energies in J, the column without the penalty with ``kinematics='qbat'``, which gives 907, 2609 and 424 with it):

.. list-table::
    :header-rows: 1
    :widths: 46 18 18 18

    * - Strain energy
      - Abaqus S4
      - with the penalty
      - without
    * - 1.8 ms, before any contact
      - 896
      - 896 (0.0 %)
      - 715 (-20 %)
    * - of it in the drill penalty
      - 116
      - 116
      - 0
    * - 6 ms, end
      - 2544
      - 2544 (0.0 %)
      - 12 % less
    * - 0.9 ms, elements of 2 mm
      - 420
      - 421 (+0.2 %)
      - 387 (-8 %)

With the factor 0.001 Abaqus itself has 678 J at 1.8 ms, crashproof 679. The penalty is a property of the element, not of the metal: it has no yield limit, it holds 13 to
16 % of the strain energy here and half as much on the finer mesh. **The triangles S3 and S3R have it too.** The manuals describe S3R as an S4R with two nodes made one (Theory Guide, degenerate elements), and
say that the shells of finite strain always have the constraint (*Section controls*); its size for a triangle is not given. Measured on 34 single elements of Abaqus 2021: a drill rotation gives the first node of the
connectivity twice the moment of the other two,

.. math::
    m_I = w_I\, s\, \kappa G t\, \frac{t^2 A}{2 (A + 10\, t^2)}\, (\theta_I - \omega), \qquad w = (2, 1, 1), \quad \kappa = 5/6,

with the factor `s` of ``*SECTION CONTROLS`` and the spin `\omega` of the triangle. ``Shell3(drilling=1.)`` gives these moments to 4e-7 in torch and compiled, and the reader sets it for S3, S3R and S3RS
(there ``DRILL STIFFNESS=OFF`` is allowed and read). `A` and `t` are those of the start; Abaqus follows the current ones, so after a stretch of 30 % its stiffness is 17 % different (S4 and S4R do the same).
The tube above with each square cut into two S3R, strain energy at 1.8 ms:

.. list-table::
    :header-rows: 1
    :widths: 46 18 18

    * - Strain energy, J
      - Abaqus S3R
      - Shell3
    * - with the penalty
      - 1016
      - 1034 (+1.8 %)
    * - of it in the drill penalty
      - 141
      - 134
    * - with the factor 0.001
      - 746
      - 813 (+9 %)

Look at ``block.edrill`` (Abaqus: ``ALLAE``) before you trust the crush force of a coarse folding mesh.


.. _shell-offset:

Nodes that are not on the mid-surface
-------------------------------------

Meshes made from drawings often lie on the outer face of a sheet. With ``offset = o`` (:class:`~crashproof.explicit.shell4.Shell4`,
:class:`~crashproof.explicit.shell4fi.Shell4FI`, :class:`~crashproof.explicit.shell3.Shell3`; ``OFFSET`` of ``*SHELL SECTION``) the nodes are `o h` above the mid-surface,
from -0.5 to 0.5; 0.5 is the top face. The strains at a point are `\varepsilon + (\zeta - o) h\,\kappa`, those of the nodes' surface plus bending, so the elements
only move their points (:func:`~crashproof.explicit.shell4.section_points`). The coupling follows from it. For an elastic sheet

.. math::
    \boldsymbol N = h \boldsymbol C (\boldsymbol\varepsilon - o h\,\boldsymbol\kappa), \qquad
    \boldsymbol M = -o h\,\boldsymbol N + \tfrac{h^3}{12}\,\boldsymbol C\boldsymbol\kappa ,

moments about the surface of the nodes, also in ``Mres``. Transverse shear, drill stiffness, hourglass control, bulk viscosity and the time step do not see the offset.

**Masses.** The mass and its centre stay on the nodes, as in Abaqus. The rotary inertia grows much more than `m (o h)^2`: Abaqus scales it, and
:func:`~crashproof.explicit.shell4.offset_gyration2` has the equation that was measured. For a side `L` and `h = 0.14 L` at the top face it is 7.9 times that of the same shell
without an offset, for `h = 0.04 L` 90 times. This is no property of the sheet. Short bending waves and fast folds are
too slow in both programs; where they matter, put the nodes on the mid-surface.

**Contact.** :mod:`crashproof.explicit.offset_surface` shows the contacts the mid-surface: the nodes moved by a vector that turns with them, a mitre at corners. All contacts, torch and
compiled, work on it unchanged, and their forces act on the nodes with the moment of the vector. Abaqus moves the surface too but gives no moment, which was seen
with friction.

.. _s4r-hourglass:

Hourglass control of S4R
------------------------

The reader of Abaqus decks gives S4R the element ``Shell4(..., hourglass='abaqus', rotary='scaled', ishell=4)``: the hourglass control, the varying transverse shear and the rotary inertia of S4R in
Abaqus/Explicit, and the warping correction. Radioss decks and models made by hand keep the control of ``hm``, ``hf``, ``hr``, and so does S4RS, which was not measured. Measured with
Abaqus/Explicit 2021 on single elements whose nodes all move as prescribed (:mod:`crashproof.explicit.s4r_hourglass` has the formulas):

.. list-table::
    :header-rows: 1
    :widths: 30 46 24

    * - What
      - Rule
      - Source
    * - patterns in the plane, and of the rotations
      - stiffness `0.0125\,G t s` and `t^2` times that, of which a part of 0.9 decays with `e^{-n/500}`, `n` the number of increments
      - that it relaxes is documented (Elements Guide, *Section controls*), the numbers are observed
    * - the same while the material flows
      - times the effective shear modulus of the increment over the elastic one, at least 0.1, mean over the thickness, half of the change in each increment (falling: twice halved)
      - the effective modulus is documented for the wave speed (Analysis Guide, *Explicit dynamic analysis*); that the control takes it, and the numbers, are observed
    * - transverse shear that varies over the element
      - elastic, `1/12` of the shear stiffness for the butterfly pattern, 0.001 of that for the crop circle; no option changes it
      - documented (Theory Guide, *Finite-strain shell element formulation*), the weights for shapes other than rectangles observed
    * - rotary inertia
      - `m (A/12 + R\,t^2/12)`, before `m (A/9 + t^2/12)`
      - `R` documented, `A/12` observed
    * - a warped element that rotates
      - no hourglass force
      - observed

**What it changes.** The old control had no stiffness, and next to no damping, against the hourglass pattern of the rotations. After a hit this pattern kept 98 % of its energy, in Abaqus 0.02 %, now 0.04 %; in a plate it
carried five times the energy it has in Abaqus. A plate with a mass on a coupling that lands obliquely slides 0.95 to 0.96 mm in 22 ms, in Abaqus 0.96 to 1.00, before 1.12 to 1.14. In a crushed square tube the hourglass and
drill energy follows Abaqus within 1 % (before -22 to -1 %), the work of the wall within 0.1 % (1.2 %). A warped square that spins lost a tenth of its kinetic energy to the hourglass control, now none.

**What is not as in Abaqus.** ``HOURGLASS=STIFFNESS`` and ``ENHANCED`` and the scale factors of ``*SECTION CONTROLS`` are read, but the default control is taken; the report of the reader says so. Two small terms that couple the crop
circle with the shear of the centre in elements that are no parallelograms are left out (natural frequencies of single elements: below 1 % for usual shapes, 4 % for the worst). In a stretch with hardening the control of Abaqus is
stiffer by about the ratio of the thickness of the start to the current one. Sections of plies keep the elastic stiffness when a ply fails.

**Cost.** 10,000 elements, one thread: 0.65 in place of 0.48 us per element and increment elastic, 1.00 in place of 0.80 us with plastic flow.

**Look at** ``block.ehg`` as with the other control; the elastic energy of the varying shear is part of it here, in Abaqus it is strain energy.


.. _shell-bulk-viscosity:

Linear bulk viscosity
---------------------

Radioss shells damp their membrane with ``dn``. That is a numerical damping of Radioss, which Abaqus does not have: the Analysis Guide names the bulk viscosity as the
damping that is on by default, everything else must be asked for. The reader of Abaqus decks therefore sets ``dn = 0`` (and ``dm = 0`` for ``s4='qeph'``), so nothing is damped twice;
:ref:`what this changes <abaqus-dn>`. Abaqus/Explicit has a linear bulk viscosity in its shells, in the membrane and in bending, on by
default. The four shells here can have it too (:mod:`crashproof.explicit.shell_viscosity`):

.. math::
    n = b_1\, \rho c_d L_e\, h\, (\dot\varepsilon_{11} + \dot\varepsilon_{22}), \qquad
    m = b_1\, \frac{h_0^2}{12}\, \rho c_b L\, h\, (\dot\kappa_{11} + \dot\kappa_{22})

`n` is added to both direct membrane forces, `m` to both direct moments, with `b_1 = 0.06` by default. Shear, spin and
rigid motion give nothing. A membrane wave of the angular frequency `\omega` and the wave number `k = \omega / c_d` loses its energy at the rate
`b_1 L_e k \omega`: the short waves that a mesh cannot carry well go first, a mode of the whole structure hardly notices.

.. list-table:: What is in the manuals of Abaqus 2021, and what was measured on single elements
    :header-rows: 1
    :widths: 30 35 35

    * - Quantity
      - Documented
      - Measured
    * - Form, `b_1 = 0.06`, no quadratic term in shells, not in the section forces, energy ``ALLVD``
      - yes
      - confirmed
    * - Length of the membrane part `L_e`
      - `A / \sqrt{\sum |\boldsymbol B_I|^2}` for the stable increment; a square of side `a` has `a / \sqrt 2`
      - the same length in the viscosity; times 0.98 in S4, times `2 / \sqrt 3` in triangles
    * - Length of the bending part `L`
      - `2 |\boldsymbol g_1 \times \boldsymbol g_2| / \max(|\boldsymbol g_1|, |\boldsymbol g_2|)`, shortest side in triangles
      - confirmed
    * - Modulus `\rho c^2`
      - that of the current material
      - membrane, and bending of S4: plane stress; bending of S4R and S3R: three-dimensional
    * - Points
      - no
      - S4: at each of its four points; the part of the area strain rate that varies in the element with the factor 0.71 in the rate and in the force
    * - Stable increment
      - times `\sqrt{1 + b_1^2} - b_1`
      - confirmed

With these the power of 412 single elements, less 6 named below, agrees within 1e-5 in bending and 5e-5 in the membrane, 1e-3 after a large stretch and 0.8 % for a unidirectional ply
(``verif/crash/shell_viscosity/single.py``). Two things are not reproduced. In plastic flow Abaqus takes a lower wave speed, down to 0.76 of the elastic
one in the cases measured; here it stays elastic. In S4 that are no rectangles the varying part is weaker than with 0.71 (0.43 in a parallelogram with an angle of 53 degrees).

The term is off unless asked for: :func:`~crashproof.explicit.shell_viscosity.set_shell_viscosity` before the solver is made, or an Abaqus deck
(:doc:`explicit_abaqus_decks`). Radioss decks do not get it. The increment becomes 6 % shorter with `b_1 = 0.06`. The energy is in ``block.evd`` and, as in the solid blocks, is part of
``block.eint`` and ``ALLIE``; subtract it to compare with ``ALLIE`` of Abaqus.

.. _abaqus-dn:

**The membrane damping dn beside it.** Before, the shells of Abaqus decks had the 0.001 of Radioss as well. A free clip that vibrates shows the difference, as energy left after 48 ms over that of the start
(``verif/crash/fuselage_drop/small_crush.py ring``):

.. list-table::
    :header-rows: 1
    :widths: 46 18 18 18

    * - Free clip
      - ``dn = 0.001``
      - ``dn = 0``
      - Abaqus S4
    * - with the bulk viscosity: energy left
      - 0.143
      - 0.143
      - 0.146
    * - with the bulk viscosity: viscous energy
      - 0.829
      - 0.857
      - 0.839
    * - without it: energy left
      - 0.411
      - 1.02
      - 1.09

Without viscosity Abaqus loses nothing, and only ``dn = 0`` agrees with that. (The energy left counts the kinetic energy at the half increments, so it can pass 1.) Where shells fold plastically ``dn`` did next to nothing: the small crush model
changes by less than its own scatter over three starts (internal energy 4336 to 4349 J before, 4337 to 4343 J after, at 36 ms, with the ties and the contact law of that time), the folding tube above by 0.1 J of 2612 J. No run became unstable, also not at the
full increment of the elements.

Cost of the compiled shells: 2 to 8 ms per increment for 150,000 shells on one thread (2 to 7 % of the element loop), the same for elements that have not moved yet
(``verif/crash/fused/time_shell4fi.py --viscosity 0,0.06``; Xeon node that others used too). The shorter increment costs another 6 %. The CUDA kernels have the term too; they were not run yet.

A strip that vibrates along its length in its fourth mode shows the formula at work. After ten periods the energy should be `\exp(-b_1 L_e k \omega T)` of that at the start:

.. code-block:: python

    import numpy as np
    from crashproof.explicit.model import CrashModel
    from crashproof.explicit.plane_stress import ElasticPlaneStress
    from crashproof.explicit.shell4 import Shell4
    from crashproof.explicit.shell_viscosity import set_shell_viscosity
    from crashproof.explicit.solver import CrashSolver

    n, a, E, rho = 40, 10., 70000., 2.7e-9                      # a free strip of 40 squares; mm, t, s, MPa
    X = np.array([(a * i, a * j, 0.) for i in range(n + 1) for j in (0, 1)])
    c = np.array([(2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1) for i in range(n)])
    k = 4 * np.pi / (n * a)                                     # fourth longitudinal mode, of frequency omega = k sqrt(E / rho)
    omega = k * (E / rho) ** 0.5
    m = CrashModel(X0=X, rot=np.ones(len(X), bool), blocks=[Shell4(c, 1., ElasticPlaneStress(E, 0., rho))], T=10 * 2 * np.pi / omega)
    m.v0 = np.outer(np.cos(k * X[:, 0]), (1., 0., 0.))          # small: 1 mm/s
    set_shell_viscosity(m, 0.06)
    s = CrashSolver(m)
    E0 = s.E['ALLKE']
    while s.t < m.T * (1 - 1e-9):
        s.step()
    b = m.blocks[0]
    left = (s.E['ALLKE'] + s.E['ALLIE'] - float(b.evd.sum())) / E0
    print('energy left %.4f, theory %.4f, viscous energy %.4f' % (left, np.exp(-0.06 * a / 2 ** 0.5 * k * omega * m.T), float(b.evd.sum()) / E0))

It prints ``energy left 0.4368, theory 0.4328, viscous energy 0.5631``.


Related options
---------------

* Drilling rotations: none by default, the penalty of Abaqus/Explicit
  (``drilling``, also in ``Shell3``; for ``Shell4FI`` with ``drill_model='nodal'``, :ref:`numbers <shell4fi-drill>`) or, for QEPH, the formulation of Zhu and Zacharia
  (``drilling_model='zhu'``), see :ref:`explicit-qeph-drilling`.
* Laminates: a :class:`~crashproof.explicit.composite.LayeredSection` as the
  material, see :doc:`composites`.
* Deletion by time step (:func:`~crashproof.explicit.shell4.set_dt_delete`)
  and the time step on damaged moduli
  (:func:`~crashproof.explicit.shell4.set_dt_damaged`), see :doc:`failure`
  and :doc:`composites`.
* Compiled versions of ``Shell4``, ``ShellQEPH`` and ``Shell3``, see
  :doc:`compiled_blocks`.


References
----------

- Dassault Systemes (2021). Abaqus 2021: Theory Guide, *Explicit dynamic analysis* and *Finite-strain shell element formulation*;
  Analysis Guide, *Explicit dynamic analysis*; Keywords Guide, *BULK VISCOSITY*.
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
