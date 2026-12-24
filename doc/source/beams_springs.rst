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
``twist_axial`` adds the axial strain `(y^2+z^2)\kappa_x^2/2` of large twist.
Warping of open sections is free (no warping degree of freedom, so no ``B31OS``).
A plastic hinge spreads over one element: its length sets the curvature, as in any
beam with one integration station.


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
        rate terms
      - points at the ``eps_max`` of the hardening, the element at ``fail_fraction``
        of the area; in a model read from an OpenRadioss deck with its first failed
        point
    * - ``Truss``
      - as ``FibreBeam``; read from an OpenRadioss deck without the rate term, which
        the Reference Guide does not apply to trusses
      - at ``eps_max``, or at the strains ``eps_t`` and ``eps_c``

None of them has a temperature term, damage or a failure criterion of
:doc:`failure`. The readers report ``/FAIL`` on beams and trusses, and the
temperature term on beams, as errors. On trusses OpenRadioss itself leaves out the
rate and temperature terms; its reader does the same and notes each term.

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
    * - ``FibreBeam``, large twist of open sections (I, L)
      - Abaqus
      - 23 % to 60 %
    * - ``Truss``, plastic, at yield; at the end
      - OpenRadioss
      - 1.4 % to 2.2 %; 0.2 %
    * - ``Truss`` with rate term
      - Abaqus
      - 2e-3

With shear and torsion together ``TYPE18`` beams differ from OpenRadioss, by 40 % to
70 % in the moments, because the sign of the twist shear strain differs;
:doc:`explicit_radioss_decks` lists this and the other known differences. The cause
of the difference in the large twist of open sections is not known; small twist
agrees.


What is not done
~~~~~~~~~~~~~~~~

* Warping of open sections (``B31OS``), quadratic beams (``B32``), tapered and
  nonlinear general sections, added beam inertia.
* Rotation releases.
* Temperature, damage and the failure criteria of the shells.
* A compiled version. On several processes or GPUs, beams, fibre beams and trusses
  run whole on every process ("yes, repeated" in :doc:`features`), so more GPUs do
  not make them faster.
* The state hand-over of :mod:`~crashproof.explicit.handover` carries all three. That of ``Beam`` holds
  its section forces only, not its plastic strain. Restart files carry everything.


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
(the universal joint is not implemented).


References
----------

- Belytschko, T., Schwer, L. and Klein, M. J. (1977). Large displacement,
  transient analysis of space frames. International Journal for Numerical
  Methods in Engineering, 11(1), 65-84.
  https://doi.org/10.1002/nme.1620110108
