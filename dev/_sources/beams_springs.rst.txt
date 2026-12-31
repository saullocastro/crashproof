Beams, trusses, springs and joints
==================================

Beams, trusses, springs and joints are element blocks like shells and solids, so
the rigid bodies that own their nodes collect their forces like any other element
force. Most of them also run compiled (:ref:`explicit-compiled-lines`). In a decomposed run every
process evaluates all of them (:doc:`explicit_distributed`).


Beams and trusses
-----------------

Four blocks of line elements:

* :class:`~crashproof.explicit.beam.Beam`: resultant beam
  (``/PROP/BEAM`` type 3), corotational in the manner of Belytschko, Schwer
  and Klein (1977), Timoshenko shear, elastic or Johnson-Cook plasticity in
  the force and moment resultants (global plasticity), with the strain-rate
  term. For frames, stiffeners and reduced models.
* :class:`~crashproof.explicit.fibre_beam.FibreBeam`: the same kinematics with
  the section integrated over points (``/PROP/TYPE18``, Abaqus ``B31`` and
  ``PIPE31`` with ``*BEAM SECTION``). Plasticity spreads through the section and
  the points fail one by one. For profiles that form plastic hinges or break.
* :class:`~crashproof.explicit.quadratic_beam.QuadraticBeam`: three-node beam (Abaqus
  ``B32``), with a node in the middle, quadratic interpolation and the
  integrated section at two points of its length. It may be curved.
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


Quadratic beam
~~~~~~~~~~~~~~

Abaqus/Explicit has one quadratic beam, ``B32``. It stops at ``PIPE32`` and
``B32OS`` ("not available in Abaqus/Explicit"), and so does the reader.
:class:`~crashproof.explicit.quadratic_beam.QuadraticBeam` has the equations of the
two-node beam at two Gauss points, each with its own axes and
section points. Two things were measured in Abaqus runs, because the guides do not give them: the nodes
get 1/6, 2/3 and 1/6 of the mass and of the rotary inertia, and the inertia is that of the
section, not scaled. crashproof uses the same shares, with one inertia at a node for all
axes, that of the torsion (`Rotary inertia`_).

Its ends can be released, a preloaded state can be handed over, and it runs in decomposed models, all as for the
two-node beams. Its small end masses
and unscaled inertia give a shorter time step than two ``B31`` of half the length. Two-node elements are the
better choice for a new model; ``B32`` is there for existing decks.


Axes of the shear forces
~~~~~~~~~~~~~~~~~~~~~~~~

In a sheared beam the section is not normal to the line of the nodes. The option ``shear_axes`` of ``Beam`` and ``FibreBeam``
says on which axes the shear forces and the moments act:

* ``'chord'``, the default: normal to the line of the nodes, the choice for OpenRadioss decks;
* ``'section'``: those of the mean rotation of the section, the choice for ``B31`` and ``PIPE31`` in Abaqus decks.

The axial force has the direction of the line of the nodes in both. That Abaqus does the same was measured: its nodal
forces are `N\boldsymbol e_1 + V_\alpha\boldsymbol n_\alpha`, with the section axes `\boldsymbol n_\alpha`, to all printed digits. The two options differ by
the product of a force and the shear strain, so a small transverse force beside a large axial force shows it most. In 21 elements
in combined motion (``verif/crash/connectors/fibre/abqaxes.py``) the forces are within 0.01 % to 1 % of those of Abaqus with ``'section'``, against
0.9 % to 10 % with ``'chord'``; at the largest motion, with 3 % of axial strain, 2 % against 12 % to 19 %.

The bending moments then agree to 0.8 %, but the torque differs by up to 5 % of the largest moment. The nodal moments of an
Abaqus element are not in balance about its axis: the shear forces act at an angle to the line of the nodes and give the
torque `L(\gamma_z V_y - \gamma_y V_z)`, which its moments leave out. crashproof keeps it, so that a free element does not
gain angular momentum. ``QuadraticBeam`` has the axes of its tangent at each integration point.


Energy in long runs
~~~~~~~~~~~~~~~~~~~

An undamped elastic frame keeps its energy, also when its members tumble. This needs two things of the element. The axial strain is
`\ln(L/L_0)`, summed over the increments as `\ln(L^{n+1}/L^n)`, so the axial force depends on the length alone. The shear and
curvature increments are taken on the axes in the middle of the increment, turned by half its twist; the notes of
:class:`~crashproof.explicit.beam.Beam` show why. On the axes at the start, the bending vibration of a member that spins about its
axis grows exponentially at any time step. crashproof did so until December 2026, and also divided the change of
length by the length at the end. The table has the sum of kinetic and elastic energy of a clamped lattice of 32 beams that starts with
random velocities of up to 30 mm/ms, without damping, 3000 increments, at 0.9 of the stable time step: its mean over the first and the last sixth of the run.

.. list-table::
    :header-rows: 1
    :widths: 46 18 18 18

    * - Block, ``rotary_inertia``
      - first sixth
      - last sixth
      - last sixth, before
    * - ``FibreBeam``, ``'scaled'`` (default)
      - 495.7
      - 493.7
      - 637.6
    * - ``FibreBeam``, ``'scaled'``, ``shear_axes='section'`` (``B31`` decks)
      - 495.8
      - 494.6
      - 682.4
    * - ``FibreBeam``, ``'section'``
      - 485.9
      - 485.8
      - 499.6
    * - ``Beam``, ``'radioss'`` (default)
      - 497.5
      - 496.1
      - 563.6
    * - ``Beam``, ``'section'``
      - 484.8
      - 483.6
      - 495.5

Part of this gain does not show in the energy balance of the solver. The work of a wrong axial force is still counted as work: in the
lattice of ``Beam`` the sum of ``ALLKE`` and ``ALLIE`` was constant to 0.1 % while the elastic energy of the section forces grew by a quarter.

OpenRadioss has no growth in a spinning beam (``whirl`` in ``verif/crash/connectors/beam``) and agrees with crashproof to 2e-4 in the bending moment there; before, crashproof
grew it by a factor of 15 in 2300 increments. It does divide by the length at the end. The axial forces of crashproof therefore differ from
those of OpenRadioss by up to 2e-4 in the single-element cases, and agreed to 3e-7 before. Abaqus/Explicit comparisons are unchanged or
closer.

In the energy of central differences a fluctuation of a few percent at 0.9 of the stable step is normal; it falls with the square of the step.
Small damping (``df=0.01``, the default of ``Beam``) removes high-frequency vibrations. It is no longer needed to hold the energy.


.. _line-bulk-viscosity:

Linear bulk viscosity
~~~~~~~~~~~~~~~~~~~~~

Abaqus/Explicit has its linear bulk viscosity in all elements, beams and trusses too, on by default. The four blocks here can have it as the shells have
theirs (:ref:`shell-bulk-viscosity`; :mod:`crashproof.explicit.line_viscosity`). The axial strain rate gives a viscous stress,

.. math::
    \sigma_v = b_1\, \rho\, c\, L\, \dot\varepsilon, \qquad c = \sqrt{E / \rho}, \qquad b_1 = 0.06 ,

with the current length `L` and density `\rho = \rho_0 L_0 / L`. A truss gets an axial force `A \sigma_v`. A beam gets an axial force from the strain rate of its centroid
and a bending moment from each curvature rate. Shear, torsion and rigid motion give nothing. A wave of the frequency `\omega` and the wave number `k` loses its energy at the rate `b_1 L k \omega`: the
waves as short as the elements go first.

.. list-table:: What is in the manuals of Abaqus 2021, and what was measured on 138 single elements
    :header-rows: 1
    :widths: 36 20 44

    * - Quantity
      - Documented
      - Measured
    * - Form `b_1 \rho c L \dot\varepsilon`, default 0.06, in all elements, energy ``ALLVD``
      - yes
      - confirmed for T3D2, B31, B32
    * - Stable increment times `\sqrt{1 + b_1^2} - b_1`
      - yes
      - confirmed
    * - Wave speed
      - that of the material
      - `\sqrt{E/\rho}` of a bar, for every Poisson's ratio
    * - Bending
      - for shells only
      - `M_v = b_1 \rho c L I \dot\kappa` about each axis; the offset of the centroid counts, the product of inertia about it does not
    * - Shear and torsion; quadratic term
      - no
      - none
    * - Length in B32
      - no
      - `L / \sqrt 6` at each of the two Gauss points
    * - Factor of ``*SECTION CONTROLS``
      - for section controls in general
      - used by T3D2, without effect on B31

The blocks that the reader makes give the measured power within 1.5e-4 for these, 1.3 % for rectangles, 1.6 % (beams) and 6 % (T3D2) in a stretch of 30 % (``verif/crash/line_viscosity/single.py``).
Two things are not reproduced:

* in plastic flow Abaqus takes a lower wave speed; its power was 0.33 to 0.45 of ours in two cases of a B31 with a circular section and 0.95 in two of a T3D2;
* PIPE31 has 0.72 to 0.81 of our power in Abaqus at `\nu \ge 0.3` and the same at `\nu = 0`; we found no rule for it. A B31 with a pipe section has the full one.

The term is off unless asked for: :func:`~crashproof.explicit.line_viscosity.set_line_viscosity` before the solver is made, or an Abaqus deck
(:doc:`explicit_abaqus_decks`). Radioss decks do not get it; they have ``dm`` and ``df``. Where a beam or a truss governs the increment, it becomes 6 % shorter, 8 to 10 % with an L section, whose offset and product of inertia couple the modes. The energy is in ``block.evd`` and part of
``block.eint`` and ``ALLIE``; subtract it to compare with ``ALLIE`` of Abaqus. The section forces do not contain the viscosity. ``Truss``, ``Beam`` and ``FibreBeam`` have it compiled too; the
CUDA kernels were not run yet.

A free square frame of 40 ``B31`` (rods of radius 5 mm, elements of 20 mm) with small random velocities shows what it does in a structure
(``verif/crash/line_viscosity/frame.py``). Energy left, and viscous energy, over the kinetic energy of the start:

.. list-table::
    :header-rows: 1
    :widths: 40 12 12 12 12 12

    * - time, ms
      - 2.5
      - 5
      - 10
      - 15
      - 20
    * - crashproof, `b_1 = 0.06`: left
      - 0.239
      - 0.189
      - 0.155
      - 0.137
      - 0.126
    * - Abaqus: left
      - 0.261
      - 0.198
      - 0.157
      - 0.137
      - 0.126
    * - crashproof: viscous
      - 0.761
      - 0.812
      - 0.845
      - 0.863
      - 0.874
    * - Abaqus: viscous
      - 0.740
      - 0.802
      - 0.843
      - 0.862
      - 0.874
    * - crashproof without it, as before: left
      - 1.00
      - 1.00
      - 1.00
      - 1.00
      - 1.00
    * - Abaqus, ``*BULK VISCOSITY`` 0, 0: left
      - 1.03
      - 1.04
      - 1.06
      - 1.05
      - 1.04

The fourth longitudinal mode of a free bar, over ten periods, against the rate above:

.. code-block:: python

    import numpy as np
    from crashproof.explicit.line_viscosity import set_line_viscosity
    from crashproof.explicit.model import CrashModel
    from crashproof.explicit.solver import CrashSolver
    from crashproof.explicit.truss import Truss

    n, L, E, rho = 40, 10., 70000., 2.7e-9                      # 40 trusses of 10 mm; mm, t, s, MPa
    X = np.outer(L * np.arange(n + 1), (1., 0., 0.))
    k = 4 * np.pi / (n * L)
    omega = k * (E / rho) ** 0.5
    m = CrashModel(X0=X, blocks=[Truss(np.c_[:n, 1:n + 1], 5., E, 0.3, rho)], T=10 * 2 * np.pi / omega)
    m.v0 = np.outer(np.cos(k * X[:, 0]), (1., 0., 0.))          # small: 1 mm/s
    set_line_viscosity(m, 0.06)
    s = CrashSolver(m)
    E0 = s.E['ALLKE']
    while s.t < m.T * (1 - 1e-9):
        s.step()
    evd = float(m.blocks[0].evd.sum())
    print('energy left %.4f, theory %.4f, viscous energy %.4f' % ((s.E['ALLKE'] + s.E['ALLIE'] - evd) / E0, np.exp(-0.06 * L * k * omega * m.T), evd / E0))

It prints ``energy left 0.3096, theory 0.3059, viscous energy 0.6904``.


Rotary inertia
~~~~~~~~~~~~~~

A node of crashproof has one rotary inertia for all axes. ``QuadraticBeam`` gives it the inertia about the axis of the beam,
`\rho L (I_{yy} + I_{zz})` times the share of the node. ``Beam`` and ``FibreBeam`` have the option ``rotary_inertia``: that of the section, or more,
such that the rotations do not limit the time step (the default). With ``rotary_inertia='section'`` the time step of the element follows from
the frequencies of its deformation modes. In short, thick elements the shear mode is the fastest and the step is shorter than that of the
default (Notes of :class:`~crashproof.explicit.beam.Beam`). Abaqus/Explicit has an inertia for each axis (``ROTARY INERTIA=EXACT``, its default):
the runs give `\rho L I_{yy}`, `\rho L I_{zz}` and their sum to 0.1 %, in the same shares. In torsion ``QuadraticBeam`` therefore has the inertia
of ``B32``, and its bending vibrations are slightly slower. The table has the first frequency of cantilevers of 100 mm and 40 mm, 4 ``B32`` or 8 ``B31``, against the
exact inertia of Abaqus:

.. list-table::
    :header-rows: 1
    :widths: 34 22 22 22

    * - Section, bending direction
      - crashproof, 100 mm
      - crashproof, 40 mm
      - Abaqus ``ISOTROPIC``, 40 mm
    * - 10 x 20, in the depth of 20 mm
      - 0 % to -0.2 %
      - 0 % to -0.7 %
      - 0 % to -0.3 %
    * - 10 x 20, in the depth of 10 mm
      - -0.6 % to -0.8 %
      - -3 % to -4 %
      - -3 %
    * - 2 x 20, in the depth of 20 mm
      - 0 %
      - 0 %
      - -9 % to -25 %
    * - 2 x 20, in the depth of 2 mm
      - -0.8 %
      - -4.5 %
      - -17 % to -34 %

The price of the exact inertia is the time step: for ``B32`` Abaqus takes 0.40 to 0.89 of that of crashproof for the 10 x 20 and a pipe,
and 0.09 for the strip 2 x 20 (``verif/crash/connectors/fibre/abqinertia.py``). ``ROTARY INERTIA=ISOTROPIC`` goes the other way: one inertia for all axes,
scaled up until the element allows the time step of a bar, `0.38 L\sqrt{\rho/E}` for ``B32`` and `0.93 L\sqrt{\rho/E}` for ``B31``. The reader
takes it as the inertia of the section and reports an approximation.


Released ends (hinges)
~~~~~~~~~~~~~~~~~~~~~~

``Beam``, ``FibreBeam`` and ``QuadraticBeam`` take ``release``, a flag for each rotation about the local
axes `x, y, z` at each end: a hinge between the element and its node. The nodal
moment at a released rotation, `-M_y + \tfrac L2 V_z` for the rotation about `y` at
the first node, is then zero in every increment, also when the section yields and with damping. The
element finds the rotation of the hinge itself and adds no unknown to the
model; the time step stays that of the element (Notes of
:meth:`~crashproof.explicit.beam.Beam.set_release`). The hinge axes turn with the element.

Only the released elements pay for it. The table has the time of the element forces of blocks of 1 and of 500
elements, all released at one end, over that of the same block without releases (one CPU core):

.. list-table::
    :header-rows: 1
    :widths: 40 30 30

    * - Block
      - Elastic
      - In plastic flow
    * - ``Beam``
      - 1.5 at most
      - 3.3 to 4.0
    * - ``FibreBeam``
      - 1.7 to 2.1
      - 4.1 to 4.4

An elastic hinge has a closed form; a plastic one evaluates the section 4 to 5 times.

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
block, with the mean axial strain of twist (`Large twist of open sections`_);
with a product of inertia ``I12``, or when the centroid or the shear centre lies off
the line of the nodes, it becomes an elastic ``FibreBeam``.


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
      - at the plastic strain ``eps_max`` of the section, or at the damage 1 of ``failure``
    * - ``FibreBeam``
      - elastic; :class:`~crashproof.explicit.plane_stress.JohnsonCookHardening` or
        :class:`~crashproof.explicit.tabulated.TabulatedHardening`, both with their
        rate terms; the Johnson-Cook temperature term with adiabatic heating
      - points at the ``eps_max`` of the hardening, the element at ``fail_fraction``
        of the area; in a model read from an OpenRadioss deck with its first failed
        point; points also by ``failure``, the element also after ``fail_points`` points
    * - ``QuadraticBeam``
      - as ``FibreBeam``
      - when the section of one of its two integration points has failed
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

The beams take one failure criterion of :doc:`failure`,
:class:`~crashproof.explicit.failure.JohnsonCookFailure`: a failure strain that depends on the triaxiality
and the strain rate, summed as damage. ``FibreBeam`` evaluates it at each point,
``Beam`` once with the resultants. A failed point loses its stress in one increment; there is
no softening.

.. list-table::
    :header-rows: 1
    :widths: 34 33 33

    * - Deck
      - What the program does (runs of single elements)
      - Reader
    * - ``/FAIL/JOHNSON`` on ``TYPE3`` and ``TYPE18`` with ``LAW2``
      - fades the force over 0.035 ms to 0.07 ms and removes the element
      - ``failure``, with ``FAILIP`` as ``fail_points`` (decks of release 2025 or later; OpenRadioss
        does not read it in older ones)
    * - ``/FAIL/JOHNSON`` on elastic beams and on trusses
      - nothing
      - ignored, with a note
    * - ``/FAIL/TENSSTRAIN``, ``/FAIL/BIQUAD``, ``/FAIL/COCKCROFT`` (the last on ``TYPE18`` only)
      - removes the element; ``BIQUAD`` also lowers the stresses of ``TYPE18`` before
      - error
    * - ``/FAIL/ENERGY``
      - the engine stops with a segmentation fault
      - error
    * - ``*SHEAR FAILURE``; ``*DAMAGE INITIATION`` with ``DUCTILE`` or ``JOHNSON COOK`` and a ``*DAMAGE EVOLUTION`` over a
        very small displacement, on ``B31``
      - each point loses its stress at the failure strain; the element goes when all points have failed
      - ``failure``, ``fail_fraction = 1``
    * - the same on ``B32``
      - the element goes when all points of one of its two sections have failed
      - the same
    * - ``*DAMAGE EVOLUTION`` over a larger displacement
      - the points soften linearly with the plastic displacement
      - error above 10 % of failure strain times element length, a note below
    * - a table of failure strains that is not constant, ``CRITERION=SHEAR``, ``TYPE=ENERGY``
      - not run
      - error

The Reference Guide lists more criteria for ``TYPE18`` (``GENE1``, ``INIEVO``, ``LEMAITRE``, ``TAB2``,
``VISUAL``); the reader reports them as errors.

The plastic work of all blocks is in ``ALLPD`` (part of ``ALLIE``).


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
      - 4e-7 to 2e-4; 2 % to 8 % with ``VP = 1``
    * - ``FibreBeam``, plastic, single motions: force; moment
      - OpenRadioss
      - 0.4 % to 1.2 %; 0.5 % to 1.7 %
    * - ``FibreBeam``, plastic torsion of rectangles
      - OpenRadioss
      - 17 %
    * - ``FibreBeam``, plastic tension and bending
      - Abaqus
      - 1.1e-3 to 7e-3
    * - ``FibreBeam``, combined motions: forces; moments
      - Abaqus
      - 0.3 % to 0.7 %; 0.5 % to 2 % (forces 3 % to 5 % with ``shear_axes='chord'``)
    * - ``FibreBeam``, twist of open sections (I, L) by 0.3 rad in 50 mm: axial force;
        torque; end bending moments
      - Abaqus
      - 0.05 %; 6 % and 22 %; 21 % and 34 %
    * - ``FibreBeam``, twist of a solid rectangle by 0.3 rad in 50 mm: axial force; torque
      - Abaqus
      - 13 %; 3 %
    * - ``Beam`` from a pipe and an asymmetric general section, elastic, combined motions: forces; moments
      - Abaqus
      - 0.3 %; 1.5 % (1.9 %; 2.2 % with ``shear_axes='chord'``)
    * - ``QuadraticBeam``, plastic, one element: tension; bending; combined (rectangle and pipe)
      - Abaqus
      - 0.05 %; 1 % to 4 %; 1 % to 4 %
    * - ``QuadraticBeam``, torsion by 0.3 rad in 50 mm: pipe; solid rectangle (torque, axial force)
      - Abaqus
      - 0.1 %; 3 %, 13 %
    * - ``QuadraticBeam``, plastic cantilever and curved arch: internal energy; plastic work
      - Abaqus
      - 0.03 %; 0.07 %
    * - Failure strain 0.05 in tension and in bending: time of failure
      - Abaqus
      - 0.29 ms and 1.23 ms, within the output interval (0.25 ms to 0.30 ms, 1.20 ms to 1.25 ms); stresses before
        0.3 MPa, 7 MPa with ``*SHEAR FAILURE`` and its hardening table
    * - ``/FAIL/JOHNSON`` in tension, compression, bending and torsion of an I: time of failure
      - OpenRadioss
      - 0.1 % of the time, one bending case 0.5 %; combined motions 1 % (``TYPE3``) and 1 % to 5 % (``TYPE18``); torsion of a
        rectangle 18 %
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

* Restrained warping of open sections (``B31OS``), nonlinear general sections, added beam inertia.
* Tapered sections. OpenRadioss has none, and Abaqus/Explicit stops at
  ``*BEAM GENERAL SECTION, TAPER`` ("not supported in Abaqus/Explicit"); it is a parameter of Abaqus/Standard. The
  reader refuses it too. Give each element its mean section instead.
* The elastic moments of Abaqus at large twist (`Large twist of open sections`_).
* A temperature in ``Beam``, and in the others temperatures given by ``/HEAT/MAT`` or a
  temperature field, heat conduction and thermal expansion.
* Softening before failure, and the failure criteria of the shells other than Johnson-Cook.
* An inertia for each axis at the nodes (`Rotary inertia`_).
* A compiled version of ``QuadraticBeam`` and of most released ends (:ref:`explicit-compiled-lines`).
* Decomposition. On several processes or GPUs, beams, fibre beams, quadratic beams and trusses
  run whole on every process ("yes, repeated" in :doc:`features`), so more GPUs do
  not make them faster.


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
- Dassault Systemes (2021). Abaqus 2021: Analysis Guide, *Explicit dynamic analysis*; Keywords Guide, *BULK VISCOSITY*.
- Johnson, G. R. and Cook, W. H. (1985). Fracture characteristics of three metals
  subjected to various strains, strain rates, temperatures and pressures.
  Engineering Fracture Mechanics, 21(1), 31-48.
  https://doi.org/10.1016/0013-7944(85)90052-9
- Altair Engineering. Radioss Reference Guide, ``/PROP/TYPE3 (BEAM)``,
  ``/PROP/TYPE18 (INT_BEAM)``, ``/MAT/LAW2 (PLAS_JOHNS)``.
  https://help.altair.com/hwsolvers/rad/
