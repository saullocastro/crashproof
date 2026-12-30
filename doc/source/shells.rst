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
hourglass control, and coarse meshes in bending. With elastic and J2 materials it runs compiled, at 0.3 to 1.5 times
the cost of ``ShellQEPH`` (:ref:`times of the compiled version <compiled-shell4fi>`).

.. _shell4fi-drill:

**Drill rotations of folding walls.** A shell has no stiffness against a rotation of a node about its normal unless the element adds one.
Where a wall folds this choice is not small: at a corner the rotation of a node about the edge of one wall is a drill rotation of the wall
beside it. ``drilling=1.`` with ``drill_model='nodal'`` adds the penalty that the Abaqus 2021 Theory Guide gives for its shells of finite
strain (sections on S4 and S4R): an elastic moment at each node against the difference between its rotation and that of the element. The reader of Abaqus
decks takes it for S4, with the factor of ``*SECTION CONTROLS``. Folding of a square tube and an open channel (50 x 50 x 120 mm, 1.2 mm, elements of 4 mm, crushed by 60 mm at 10 m/s, with
``verif/crash/shell4/drill_fold.py``; energies in J):

.. list-table::
    :header-rows: 1
    :widths: 46 18 18 18

    * - Strain energy
      - Abaqus S4
      - with the penalty
      - without
    * - 1.8 ms, before any contact
      - 896
      - 907 (+1.3 %)
      - 715 (-20 %)
    * - of it in the drill penalty
      - 116
      - 116
      - 0
    * - 6 ms, end
      - 2544
      - 2609 (+2.6 %)
      - 12 % less
    * - 0.9 ms, elements of 2 mm
      - 420
      - 424 (+0.9 %)
      - 387 (-8 %)

With the factor 0.001 Abaqus itself has 678 J at 1.8 ms. The penalty is a property of the element, not of the metal: it has no yield limit, it holds 13 to
16 % of the strain energy here and half as much on the finer mesh. Look at ``block.edrill`` (Abaqus: ``ALLAE``) before you trust the crush force of a coarse folding mesh.


Related options
---------------

* Drilling rotations: none by default, the penalty of Abaqus/Explicit
  (``drilling``; for ``Shell4FI`` with ``drill_model='nodal'``, :ref:`numbers <shell4fi-drill>`) or, for QEPH, the formulation of Zhu and Zacharia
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
