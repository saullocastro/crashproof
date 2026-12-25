Beams, trusses, springs and joints
==================================

Beams, trusses, springs and joints are element blocks like shells and solids, so
the rigid bodies that own their nodes collect their forces like any other element
force. They run in torch: there is no compiled version, and in a decomposed run every
process evaluates all of them (:doc:`explicit_distributed`).


Beams and trusses
-----------------

Three blocks of two-node elements:

* :class:`~crashproof.explicit.beam.Beam`: resultant beam
  (``/PROP/BEAM`` type 3), corotational in the manner of Belytschko, Schwer
  and Klein (1977), Timoshenko shear, elastic or Johnson-Cook plasticity in
  the force and moment resultants (global plasticity), with the strain-rate
  term. For frames, stiffeners and reduced models.
* :class:`~crashproof.explicit.fibre_beam.FibreBeam`: the same kinematics with
  the section integrated over points (``/PROP/TYPE18``, Abaqus ``B31`` and
  ``PIPE31`` with ``*BEAM SECTION``). Plasticity spreads through the section and
  the points fail one by one. For profiles that form plastic hinges or break.
* :class:`~crashproof.explicit.truss.Truss`: bar (``/PROP/TRUSS``,
  Abaqus ``T3D2``), axial stress only, any hardening law of the shells with its
  rate term, area constant, following Poisson's ratio or of constant volume, a gap
  before it takes compression, removal at a plastic strain or at a strain
  in tension or compression. It adds no rotations.

The section of a beam keeps its shape: a tube wall that buckles locally needs
shells.


Integrated beam
~~~~~~~~~~~~~~~

The strains of a point `(y, z)` of the section follow from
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
``twist_axial`` adds the axial strain of large twist, `(y^2+z^2)\kappa_x^2/2` at each
point or its mean over the section (`Large twist of open sections`_).
Warping of open sections is free (no warping degree of freedom, so no ``B31OS``).
A plastic hinge spreads over one element: its length sets the curvature, as in any
beam with one integration station.


Released ends (hinges)
~~~~~~~~~~~~~~~~~~~~~~

``Beam`` and ``FibreBeam`` take ``release``, a flag for each rotation about the local
axes `x, y, z` at each end: a hinge between the element and its node. The nodal
moment at a released rotation, `-M_y + \tfrac L2 V_z` for the rotation about `y` at
the first node, is then zero in every increment, also when the section yields and with damping. The
element finds the rotation of the hinge itself and adds no unknown to the
model; the time step stays that of the element (Notes of
:meth:`~crashproof.explicit.beam.Beam.set_release`). The hinge axes turn with the element.

* OpenRadioss: the rotation code ``wX1 wY1 wZ1 wX2 wY2 wZ2`` of ``/PROP/BEAM`` and
  ``/PROP/TYPE18``.
* Abaqus: ``*RELEASE`` with ``M1`` (local `y`), ``M2`` (`z`), ``T`` (`x`) and their
  combinations. This is a keyword of Abaqus/Standard; Abaqus/Explicit stops at it. The reader
  accepts it, so that a frame can be moved from one program to the other.

Neither program releases translations at the end of a beam, and neither does
crashproof: a sliding connection is a :class:`~crashproof.explicit.joints.KJoint2` or a
:class:`~crashproof.explicit.spring.Spring13`.

A short beam with a released bending rotation differs from OpenRadioss. There the
measured shear force of an element released at one end is exactly a quarter of that of
the unreleased element, the factor of a beam without shear deformation, and it
stays elastic when the section yields, so that the end moment is not zero.
crashproof condenses the element with its shear
stiffness, which gives the deflections of Timoshenko beam theory and zero moment at the hinge. The largest differences
in the runs were 5 % of the moments for an elastic ``TYPE3`` element of
slenderness 5 to 8, and 36 % of the forces for an elastic ``TYPE18`` box of
slenderness 2. Elements released in torsion, or in bending at both ends, agree.


Sections
~~~~~~~~

:mod:`crashproof.explicit.beam_sections` gives the points, their areas and the
elastic constants of a section.

.. list-table::
    :header-rows: 1
    :widths: 30 40 30

    * - Function
      - Sections
      - Not available
    * - :func:`~crashproof.explicit.beam_sections.radioss_section`
      - ``Isect`` 1 to 5 and 10 to 31, with ``NITR``
      - ``Isect`` 21, whose arms the manual does not dimension
    * - :func:`~crashproof.explicit.beam_sections.points_section`
      - points and areas given one by one (``Isect`` 0)
      -
    * - :func:`~crashproof.explicit.beam_sections.abaqus_section`
      - ``RECT``, ``CIRC``, ``PIPE``, ``BOX``, ``I``, ``L``, ``TRAPEZOID``,
        ``HEX``, ``ARBITRARY``
      - ``ELBOW``, ``THICK PIPE``

:class:`~crashproof.explicit.beam.Beam` takes the area, the two second moments of
area and the torsion constant instead. ``*BEAM GENERAL SECTION`` becomes this
block, turned to the principal axes; when the centroid or the shear centre lies off
the line of the nodes it becomes an elastic ``FibreBeam``.


Materials and failure
~~~~~~~~~~~~~~~~~~~~~

.. list-table::
    :header-rows: 1
    :widths: 20 40 40

    * - Block
      - Material
      - Removal
    * - ``Beam``
      - elastic; Johnson-Cook hardening with the rate term, on the total strain rate
      - at the plastic strain ``eps_max`` of the section
    * - ``FibreBeam``
      - elastic; :class:`~crashproof.explicit.plane_stress.JohnsonCookHardening` or
        :class:`~crashproof.explicit.tabulated.TabulatedHardening`, both with their
        rate terms; the Johnson-Cook temperature term with adiabatic heating
      - points at the ``eps_max`` of the hardening, the element at ``fail_fraction``
        of the area; in a model read from an OpenRadioss deck with its first failed
        point
    * - ``Truss``
      - as ``FibreBeam``; read from an OpenRadioss deck without the rate term, which
        the Reference Guide does not apply to trusses
      - at ``eps_max``, or at the strains ``eps_t`` and ``eps_c``

``FibreBeam`` and ``Truss`` take ``thermal``
(:class:`~crashproof.explicit.plane_stress.AdiabaticHeating`), as the shells and solids do: the
plastic work heats each point, points do not exchange heat, and the
temperature lowers the flow stress. The reader of Abaqus decks uses it in an ``ADIABATIC`` step, or at the constant
initial temperature otherwise.

OpenRadioss applies the temperature term of ``PLAS_JOHNS`` to beams only together
with ``/HEAT/MAT`` (Reference Guide, ``/MAT/LAW2``). Its runs confirm it: elements with ``m`` and ``rhoC_p`` have
the forces of elements without. On trusses it leaves out the rate
and temperature terms. The reader does the same and notes each term.

None of the blocks has damage or a failure criterion of :doc:`failure`. The readers
report ``/FAIL`` on beams and trusses as an error.

The plastic work of all three is in ``ALLPD`` (part of ``ALLIE``).


Contact
~~~~~~~

* :class:`~crashproof.explicit.contact_extra.Type11` takes the elements as lines, with
  the section size `\sqrt{A}` and the stiffness `E\sqrt{A}`.
* As secondary nodes of ``/INTER/TYPE7`` and ``/INTER/TYPE24`` their nodes get the
  gap `\sqrt{A}/2` and the stiffness `E\sqrt{A}`.
* They take no part in the general contact of an Abaqus deck, which in Abaqus
  includes their edges. The reader reports it as an approximation.


Output
~~~~~~

The elements are lines in the frames of the run folder and in the VTK files. The
fields are ``SF`` (axial and shear forces), ``SM`` (torque and bending moments),
``LE`` (logarithmic axial strain), ``PEEQ`` (the largest of the section points),
``Mises`` (as ``PEEQ``, not for ``Beam``) and ``FAILED`` (failed fraction of the section); the histories have the same
quantities per element (:doc:`explicit_agent_output`). Forces and moments are in the
element axes and refer to the line of the nodes, those of Abaqus (``SM``) to the
centroid. The stresses of single points are in memory only (``sigf``, ``svf``).


Comparison with OpenRadioss and Abaqus
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The largest differences over the history, relative to the largest value. All cases
are in :doc:`explicit_verification` and ``verif/crash/connectors/fibre``.

.. list-table::
    :header-rows: 1
    :widths: 50 25 25

    * - Case
      - Against
      - Difference
    * - ``Beam``, rate term, single motions
      - OpenRadioss
      - 3e-7 to 5e-5; 2 % to 8 % with ``VP = 1``
    * - ``FibreBeam``, plastic, single motions: force; moment
      - OpenRadioss
      - 0.4 % to 1.2 %; 0.5 % to 1.7 %
    * - ``FibreBeam``, plastic torsion of rectangles
      - OpenRadioss
      - 17 %
    * - ``FibreBeam``, plastic tension and bending
      - Abaqus
      - 1.1e-3 to 7e-3
    * - ``FibreBeam``, combined motions
      - Abaqus
      - 3 % to 5 %
    * - ``FibreBeam``, twist of open sections (I, L) by 0.3 rad in 50 mm: axial force;
        torque; end bending moments
      - Abaqus
      - 0.05 %; 6 % and 22 %; 21 % and 34 %
    * - ``FibreBeam``, twist of a solid rectangle by 0.3 rad in 50 mm: axial force; torque
      - Abaqus
      - 13 %; 3 %
    * - Frame with released ends, large deflection: displacements; forces; moments
      - Abaqus/Standard
      - 0.5 %; 0.1 %; 0.3 %
    * - ``FibreBeam`` and ``Truss``, adiabatic: temperature rise; end loads
      - Abaqus
      - 0.2 %; 0.5 % (transverse force 1.3 %)
    * - ``Truss``, plastic, at yield; at the end
      - OpenRadioss
      - 1.4 % to 2.2 %; 0.2 %
    * - ``Truss`` with rate term
      - Abaqus
      - 2e-3

With shear and torsion together ``TYPE18`` beams differ from OpenRadioss, by 40 % to
70 % in the moments, because the sign of the twist shear strain differs;
:doc:`explicit_radioss_decks` lists this and the other known differences.


Large twist of open sections
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A bar twisted by `\kappa_x` per length lengthens its fibres by `\tfrac12 r^2 \kappa_x^2`,
`r^2 = y^2 + z^2`. In an I or an L section the fibres far from the axis stretch
most, and this strain soon exceeds the yield strain. Abaqus does not use it point by point: "we consider only the
average axial strain due to the second-order twist term" (Theory Guide, 3.5.2),

.. math::

    \bar\varepsilon = \tfrac12 \bar r^2 \kappa_x^2, \qquad \bar r^2 = \frac1A \int_A (y^2 + z^2)\,\mathrm dA .

Its runs show this strain to five digits in 22 elements, with the same stress at every point of an
open section. ``twist_axial='average'``, the choice for Abaqus decks, does the
same; earlier versions used the strain of each point, which gave axial forces up
to 39 % off. ``twist_axial=True`` keeps the strain of each point. It is the better description of a real open
section, because the tension of the outer fibres is what stiffens it.

The torque and the end bending moments still differ from Abaqus, and the difference grows with
the twist:

.. list-table::
    :header-rows: 1
    :widths: 20 13 13 13 13 13 13

    * - Twist in 50 mm (rad)
      - I: axial force
      - I: torque
      - I: end bending
      - L: axial force
      - L: torque
      - L: end bending
    * - 0.057
      - 0.5 %
      - 0.5 %
      - 4 %
      - 0.5 %
      - 1.5 %
      - 17 %
    * - 0.117
      - 0.2 %
      - 1.2 %
      - 8 %
      - 0.2 %
      - 5 %
      - 16 %
    * - 0.177
      - 0.2 %
      - 2.5 %
      - 11 %
      - 0.1 %
      - 9 %
      - 16 %
    * - 0.237
      - 0.05 %
      - 4 %
      - 15 %
      - 0.05 %
      - 16 %
      - 25 %
    * - 0.297
      - 0.03 %
      - 6 %
      - 21 %
      - 0.04 %
      - 22 %
      - 34 %

The sections are an I of 30 mm by 20/16 mm and an L of 20 mm by 30 mm, walls of 1.5 mm to 3 mm, yield stress 300 MPa
(``verif/crash/connectors/fibre/twist_error.py``). ``test_large_twist_of_open_sections`` fails when a difference grows.

The rest comes from a term that Abaqus adds to the nodal moments but does not show in its section
forces or describe in its guides. For sections with two axes of symmetry the runs give the
torque `G \kappa_x^3 (\int r^4\,\mathrm dA - A \bar r^4)`, to about 1 % or better. For unsymmetric sections it also has bending parts, for
which no rule was found. The term stays elastic when the section yields, so it
overtakes the plastic torque at large twist. crashproof leaves it out. Warping is not
the cause: ``B31`` has no warping degree of freedom, and ``B31OS``, which has one, exists only in
Abaqus/Standard. Where the twist of an open profile matters, model it with shells.


What is not done
~~~~~~~~~~~~~~~~

* Restrained warping of open sections (``B31OS``), quadratic beams (``B32``), tapered and
  nonlinear general sections, added beam inertia.
* The elastic moments of Abaqus at large twist (`Large twist of open sections`_).
* The axial strain of twist in ``Beam``. Abaqus applies it to linear general sections too; ``Beam``
  leaves it out, which contributes to the 3 % to 4 % found in combined motions.
* A temperature in ``Beam``, and in the others temperatures given by ``/HEAT/MAT`` or a
  temperature field, heat conduction and thermal expansion.
* Damage and the failure criteria of the shells.
* A compiled version. On several processes or GPUs, beams, fibre beams and trusses
  run whole on every process ("yes, repeated" in :doc:`features`), so more GPUs do
  not make them faster.
* The state hand-over of :mod:`~crashproof.explicit.handover` carries all three. That of ``Beam`` holds
  its section forces, plastic strain, axes and removal state; its length and mass follow from the
  deformed nodes. Restart files carry everything.


Springs
-------

:class:`~crashproof.explicit.spring.Spring4` (``/PROP/SPRING``, axial) and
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


Joints
------

:class:`~crashproof.explicit.joints.KJoint2` (``/PROP/KJOINT2``): penalty
joints between two nodes, usually of two rigid bodies: spherical,
revolute, cylindrical, planar, translational, Oldham, fixed and free
(the universal joint is not implemented). A spherical joint of two separate
nodes uses the global axes, the other types the line between the nodes.


References
----------

- Belytschko, T., Schwer, L. and Klein, M. J. (1977). Large displacement,
  transient analysis of space frames. International Journal for Numerical
  Methods in Engineering, 11(1), 65-84.
  https://doi.org/10.1002/nme.1620110108
- Dassault Systemes (2016). Abaqus Theory Guide, 3.5.2 "Beam element formulation";
  Abaqus Analysis User's Guide, 35.5.1 "Element end release".
- Altair Engineering. Radioss Reference Guide, ``/PROP/TYPE3 (BEAM)``,
  ``/PROP/TYPE18 (INT_BEAM)``, ``/MAT/LAW2 (PLAS_JOHNS)``.
  https://help.altair.com/hwsolvers/rad/
