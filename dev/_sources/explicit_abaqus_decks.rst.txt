Reading Abaqus/Explicit decks
=============================

Abaqus/Explicit is the reference of the coupon work and of most composite
checks of the general solver. :func:`crashproof.explicit.from_abaqus.model_from_abaqus`
runs an Abaqus/Explicit input deck (``.inp``, written by Abaqus/CAE or by
hand) unchanged in the general solver, for the features crashproof has, and
says exactly what it did with every keyword of the deck.


Two layers: parser and builder
------------------------------

:class:`crashproof.abaqus.AbaqusInput` knows the keyword language, not the
mechanics: ``*INCLUDE``, comment lines, keyword and element continuation
lines, keywords, parameters and names in any case, quoted names, flat decks
and part/assembly decks (``*PART``, ``*ASSEMBLY``, ``*INSTANCE`` with its
translation and rotation, mesh data inside instances, assembly nodes and
elements), ``*NODE``, ``*ELEMENT``, ``*NSET``/``*ELSET`` (lists, set names,
``GENERATE``, ``ELSET=``, ``INSTANCE=``), instance-qualified names
(``INSTANCE.NAME`` for a set or surface of a part, ``INSTANCE.label`` for a
node or element), ``*SURFACE`` (element faces ``S1``-``S6``, ``SPOS``,
``SNEG``; ``S1``-``S4`` of tetrahedra and ``S1``-``S5`` of wedges, numbered so
that the normal points out of the element, a face of a ten-node tetrahedron
split into its four flat triangles as for :class:`~crashproof.explicit.tetpenta.Tet10M`;
node-based surfaces) and ``*ORIENTATION``. The instance
transformation follows the Abaqus Keywords Reference Guide: the translation
first, then the rotation by the angle given about the axis through the points
`a` and `b` (right-handed about `b - a`), in global coordinates; Abaqus/Explicit
writes the same node coordinates (``impact_steel`` below, 9 digits). It keeps
materials, interactions, sections, constraints and steps as
:class:`~crashproof.abaqus.Keyword` objects, each with the options that
belong to it.

:func:`~crashproof.explicit.from_abaqus.model_from_abaqus` maps them onto a
:class:`~crashproof.explicit.model.CrashModel` with the blocks, materials and
constraints of the general solver, as
:func:`~crashproof.explicit.from_radioss.model_from_radioss` does for OpenRadioss
decks. Its Notes are the authoritative list of the mapping. A run::

    from crashproof.explicit.from_abaqus import model_from_abaqus, agent_output_from_abaqus
    from crashproof.explicit.solver import CrashSolver

    model = model_from_abaqus('plate.inp')               # raises if something is not reproduced
    solver = CrashSolver(model, device='cuda')
    out = agent_output_from_abaqus(solver, 'run_plate')  # *OUTPUT requests -> run folder
    solver.run()

The coupon solver can use the same parser:
``crashproof.build.model_from_deck(path, reader='input')`` builds the coupon
model through :func:`crashproof.abaqus.coupon_deck`; the coupon decks give the
same model and the same run, bitwise, as with :class:`crashproof.deck.AbaqusDeck`.


Report of unsupported keywords
------------------------------

Every keyword of the deck ends with one or more actions in
``model.abaqus.report``: ``mapped``, ``approximated`` (a warning
:class:`~crashproof.explicit.from_abaqus.AbaqusWarning`: the keyword is used
with a documented difference, e.g. Gauss integration through the shell
thickness replaced by equally spaced points), ``ignored`` (a warning, for keywords without effect on the
mechanics: ``*HEADING``, ``*PREPRINT``, ``*RESTART``, output variables that
are not written) or ``error`` (not reproduced). A keyword that no rule
handles, and every parameter that its rule does not know, is an error: nothing
is dropped silently. With ``strict=True`` (default) errors raise
:class:`NotImplementedError` listing them; ``strict=False`` builds the model
without them. Each entry has ``keyword``, ``file``, ``line``, ``parameters``,
``action`` and ``message``; ``model.abaqus.to_json(path, all_keywords=True)``
writes all of them.

From the command line::

    python -m crashproof.explicit.from_abaqus deck.inp --check [--json report.json]

prints the counts and the non-mapped entries and exits with status 1 if the
deck has errors (2 if it cannot be read).


Supported keywords
------------------

.. list-table::
    :header-rows: 1
    :widths: 32 68

    * - Keyword
      - Mapping
    * - ``*SHELL SECTION`` on ``S4R``, ``S4RS``
      - :class:`~crashproof.explicit.shell4.Shell4` (Belytschko-Tsay), drill
        penalty 1 (S4R); S4R with the hourglass control, transverse shear and rotary inertia of Abaqus (:ref:`s4r-hourglass`), ``S4RS`` with those of
        crashproof; thickness update (``ithick``; ``POISSON=0``: constant
        thickness, another number or ``ELASTIC``: approximated), booking of the
        viscous hourglass work by ``hg_visc_energy`` of the reader; homogeneous: ``n``
        (odd, at most 15) equally spaced points with Simpson weights, as
        Abaqus (``thickness_rule='simpson'``; ``'trapezoid'`` of the reader
        gives the crashproof default weights, approximated; ``SECTION
        INTEGRATION=GAUSS``: equally spaced points, approximated); ``COMPOSITE``: :class:`~crashproof.explicit.composite.LayeredSection`,
        ``(n + 1) // 2`` Gauss points per ply of ``n`` Abaqus points (1:
        midpoint), ply angles about the local 1 axis of ``ORIENTATION``
        (default the projection of global X); transverse shear stiffness from the plies (``shear_factor='section'``), or the
        values of ``*TRANSVERSE SHEAR STIFFNESS``, as the Abaqus Analysis User's Guide documents for S3, S3R, S4 and S4R
        (2016, section 29.6.4); ``S4RS`` keeps 5/6 of the mean moduli (approximated)
    * - ``S4``, ``S3R``, ``S3``
      - :class:`~crashproof.explicit.shell4fi.Shell4FI`,
        :class:`~crashproof.explicit.shell3.Shell3` (approximated); ``s4='qeph'`` or ``'shell4'`` of the reader takes a shell with one point
        in the plane for ``S4``, :class:`~crashproof.explicit.shell4.ShellQEPH` or :class:`~crashproof.explicit.shell4.Shell4`: cheaper.
        S4 has the strains of Abaqus (``kinematics='s4'``, :ref:`shell4fi-s4`), the triangles a third of their mass at each node.
        No shell of an Abaqus deck has the membrane damping ``dn`` of Radioss (:ref:`the damping dn <abaqus-dn>`).
        All have the drill penalty of Abaqus (:ref:`numbers <shell4fi-drill>`);
        ``S4`` has the transverse shear and the rotary inertia of Abaqus (:ref:`numbers <shell4fi-abaqus-shear>`)
    * - ``*SECTION CONTROLS``, eighth entry; ``DRILL STIFFNESS``
      - factor of the drill penalty of ``S4``, ``S4R``, ``S3`` and ``S3R``; ``OFF`` only for ``S3RS`` and ``S4RS``, as in Abaqus
    * - ``*CONTACT CONTROLS ASSIGNMENT, NODAL EROSION``
      - ``NO`` (default): the nodes of deleted elements stay in the general contact; ``YES``: they leave it
    * - ``*SHELL SECTION`` on ``SC8R``
      - :class:`~crashproof.explicit.tshell.TShell8`, homogeneous only
    * - ``*SOLID SECTION`` on ``C3D8R``
      - :class:`~crashproof.explicit.hex8r.Hex8R`, Jaumann rate, Abaqus bulk
        viscosity; ``HOURGLASS=ENHANCED`` -> ``'enhanced'``, relax stiffness
        (default) -> ``'abaqus'``, stiffness -> ``'abaqus_stiffness'``, the
        controls measured in Abaqus/Explicit (:ref:`c3d8r-hourglass`);
        combined -> ``'stiffness'`` (approximated); viscous -> ``'viscous'``
    * - ``C3D8``
      - :class:`~crashproof.explicit.hex8r.Hex8R` with physical stabilisation
        (approximated; ``c3d8='error'`` refuses it)
    * - ``*SOLID SECTION`` on ``C3D4``
      - :class:`~crashproof.explicit.tetpenta.Tet4` (constant strain, as C3D4)
    * - ``C3D10M``
      - :class:`~crashproof.explicit.c3d10m.C3D10M`, the element measured in
        Abaqus/Explicit (:ref:`c3d10m`): every element gets an internal node,
        after the nodes of the deck; ``HOURGLASS`` of the section controls
        not used. ``C3D10`` with ``c3d10='tet10m'`` ->
        :class:`~crashproof.explicit.tetpenta.Tet10M`
    * - ``C3D6``
      - :class:`~crashproof.explicit.tetpenta.Penta6` (approximated: six points
        with mean dilatation; Abaqus/Explicit runs C3D6 as the one-point C3D6R)
    * - ``C3D10``
      - error by default; ``c3d10='tet10m'`` runs it as
        :class:`~crashproof.explicit.tetpenta.Tet10M` (approximated)
    * - ``*COHESIVE SECTION`` on ``COH3D8``
      - :class:`~crashproof.explicit.cohesive.Cohesive8`, ``RESPONSE=TRACTION
        SEPARATION``, constitutive thickness `T_0` (stiffness `E/T_0`)
    * - ``R3D4``, ``R3D3``, ``*RIGID BODY`` (``REF NODE``, ``ELSET``,
        ``PIN NSET``, ``TIE NSET``), ``MASS``/``*MASS``,
        ``ROTARYI``/``*ROTARY INERTIA``
      - :class:`~crashproof.explicit.rigid.RigidBody` (inertia as computed,
        reference node moved to the centre of mass), deformable elements of
        the body lumped to its nodes; point masses. A point mass on the
        reference node stays there (the contact gives the massless nodes of
        the body a share of its mass,
        :func:`~crashproof.explicit.rigid.contact_masses`); without
        ``*ROTARY INERTIA`` such a body gets the inertia of its mass spread
        over its nodes (approximated; it matters only for free rotations)
    * - ``*SPRING`` / ``*DASHPOT`` on ``SPRINGA``, ``DASHPOTA`` (linear;
        ``NONLINEAR`` springs)
      - massless :class:`~crashproof.explicit.spring.Spring4` (axial, along the
        current line of the nodes); time step from the masses of the nodes
        (:func:`~crashproof.explicit.spring.massless_dt`, the effective-mass
        bound of the fasteners). Nonlinear tables are extrapolated linearly
        (approximated); errors: ``SPRING1``, ``SPRING2``, ``DASHPOT1``,
        ``DASHPOT2`` (Abaqus/Standard only), dependencies, nonlinear dashpots
    * - ``*DENSITY``, ``*ELASTIC`` (``ISOTROPIC``, ``LAMINA``,
        ``ENGINEERING CONSTANTS`` on shells, ``TRACTION``)
      - plane-stress, solid, orthotropic ply and cohesive materials
    * - ``*HYPERELASTIC`` (``NEO HOOKE``, ``MOONEY-RIVLIN``, ``POLYNOMIAL``
        ``N`` <= 2, ``REDUCED POLYNOMIAL``, ``YEOH``, ``OGDEN``,
        ``ARRUDA-BOYCE``; coefficients given, ``MODULI``),
        ``*VISCOELASTIC, TIME=PRONY``, ``*MULLINS EFFECT``
      - :mod:`crashproof.explicit.hyperelastic` on solid elements;
        ``D1 = 0``: `K_0 = 20\mu_0` (approximated); test data (fitting),
        ``MARLOW``, ``VAN DER WAALS``, frequency-domain data: errors
    * - ``*PLASTIC`` (tabular, rate column; ``HARDENING=JOHNSON COOK``),
        ``*RATE DEPENDENT, TYPE=JOHNSON COOK``
      - J2 plasticity, held flat after the last point; rate term with the
        plastic strain rate of the previous increment (approximated);
        Johnson-Cook temperature term (``m``, melting and transition
        temperatures)
    * - ``*SPECIFIC HEAT``, ``*INELASTIC HEAT FRACTION``, ``*DYNAMIC,
        EXPLICIT, ADIABATIC`` (or ``*ADIABATIC``), ``*INITIAL CONDITIONS,
        TYPE=TEMPERATURE``
      - :class:`~crashproof.explicit.plane_stress.AdiabaticHeating` of the
        Johnson-Cook materials (uniform initial temperature; the mean of a
        non-uniform one, approximated)
    * - ``*DAMAGE INITIATION, CRITERION=DUCTILE``, ``SHEAR`` (``KS``),
        ``JOHNSON COOK`` + ``*DAMAGE EVOLUTION, TYPE=DISPLACEMENT`` or
        ``ENERGY``, ``SOFTENING=LINEAR`` or ``EXPONENTIAL``, ``DEGRADATION``,
        ``MAX DEGRADATION``, ``ELEMENT DELETION`` of ``*SECTION CONTROLS``
      - :class:`~crashproof.explicit.ductile.DuctileDamage` on isotropic
        plastic shells and solids (not in composite sections); a shell is deleted
        when one place in its plane has at most one section point left
        (``one_left=True``, Abaqus 2021 Materials Guide, "Element deletion driven
        by material failure in Abaqus/Explicit");
        ``*DAMAGE STABILIZATION`` ignored, as Abaqus/Explicit does (it gives
        the same history with and without it)
    * - ``*DAMAGE INITIATION, CRITERION=HASHIN``, ``*DAMAGE EVOLUTION,
        TYPE=ENERGY``, ``*DAMAGE STABILIZATION``, ``MAX DEGRADATION``
      - :class:`~crashproof.explicit.ply_damage.PlyDamage`
    * - ``*DAMAGE INITIATION, CRITERION=QUADS`` + ``*DAMAGE EVOLUTION``
        (``BK``, ``POWER LAW``, mode independent)
      - :class:`~crashproof.explicit.cohesive.BilinearTractionSeparation`
    * - ``DENSITY`` of ``*SHELL SECTION`` (mass per area)
      - added to the mass of the material, as density of the elements; also for the shells of a ``*RIGID BODY``; an error on ``SC8R``
    * - ``OFFSET`` of ``*SHELL SECTION`` (a number from -0.5 to 0.5, ``SPOS``, ``SNEG``)
      - ``offset`` of the shells for S4, S4R, S4RS, S3, S3R, homogeneous and ``COMPOSITE``, with the contact surface on the mid-surface (:ref:`shell-offset`). Errors: a distribution, larger
        offsets, ``s4='qeph'``, a ``*TIE`` on such shells, such shells in a ``*RIGID BODY``, and contact when they share nodes with solids. ``*SHELL GENERAL SECTION`` is not read at all
    * - Other parameters of ``*SHELL SECTION``, ``*SOLID SECTION``, ``*BEAM SECTION``, ``*MASS`` and ``*ROTARY INERTIA``
      - ignored with a warning: ``LAYUP``, ``THICKNESS MODULUS`` and ``STACK DIRECTION`` (they concern other elements or are names), ``ORIENTATION`` of isotropic shells,
        ``TEMPERATURE`` and ``CONTROLS`` of beams, ``ALPHA`` (mass proportional damping) and ``COMPOSITE`` (Abaqus/Standard) of masses. Errors: ``NODAL THICKNESS``,
        ``SHELL THICKNESS``, ``SYMMETRIC``, ``TEMPERATURE`` of shells, ``TYPE=ANISOTROPIC`` and ``ORIENTATION`` of masses, all others. On elements of a rigid body
        the parameters that change mass or contact are errors, the rest is ignored with a warning
    * - ``*NONSTRUCTURAL MASS`` (``UNITS=TOTAL MASS``, ``MASS PER VOLUME``, ``MASS PER AREA``; ``DISTRIBUTION``) on shells and solids
      - density of the elements, by the ratio of nonstructural to structural mass; ``MASS PER LENGTH``, beams, trusses, cohesive elements and
        rigid bodies are errors
    * - ``*STEP``, ``*DYNAMIC, EXPLICIT``, ``*BULK VISCOSITY``, ``*FIXED MASS
        SCALING`` / ``*VARIABLE MASS SCALING`` (``DT``, ``BELOW MIN``)
      - ``T``, ``dt_factor`` (0.9 times ``SCALE FACTOR``, which does not change the stiffness of the general contact), bulk viscosity of
        the solids and, its linear part, of the shells, beams and trusses (0.06 and 1.2 without the keyword or its data line, times the factors of ``*SECTION
        CONTROLS``, which beams do not use; :ref:`shell-bulk-viscosity`, :ref:`line-bulk-viscosity`), ``dt_min_target``; ``DIRECT USER CONTROL`` and
        the largest increment (fourth entry of ``*DYNAMIC, EXPLICIT``) cap the increment
    * - ``*BOUNDARY`` (dofs, ``ENCASTRE``, ``PINNED``, ``X/Y/ZSYMM``,
        ``X/Y/ZASYMM``; ``TYPE=DISPLACEMENT``, ``VELOCITY``), ``*AMPLITUDE``
        (``TABULAR``, ``SMOOTH STEP``)
      - :class:`~crashproof.explicit.model.Prescribed`; a displacement
        without amplitude is held (Abaqus/Explicit ignores the jump, with a
        warning; checked)
    * - ``*INITIAL CONDITIONS`` (``VELOCITY``, ``ROTATING VELOCITY``),
        ``*CLOAD``, ``*DSLOAD``/``*DLOAD`` ``P``, ``*DLOAD`` ``GRAV`` on element sets (with their point masses) or the whole model
      - ``v0``, ``w0``, :class:`~crashproof.explicit.model.Load`,
        :class:`~crashproof.explicit.pressure.Pressure`, :class:`~crashproof.explicit.from_abaqus.ElementGravity`
    * - ``*COUPLING`` + ``*KINEMATIC`` / ``*DISTRIBUTING``, ``*MPC`` (``BEAM``,
        ``TIE``), ``*TIE``
      - :class:`~crashproof.explicit.rbe.RBE2`, :class:`~crashproof.explicit.rbe.RBE3`,
        :class:`~crashproof.explicit.tied.TiedType2`: node to surface (also without ``TYPE``) with the shape functions at the projection, ``TYPE=SURFACE TO SURFACE`` with an average over the secondary faces
        (:func:`~crashproof.explicit.tie_groups.surface_average`); ``NO ROTATION`` -> ``free_rotation``, pinned at the face of the main shell (node to surface, ``face``, with the thickness of the face that holds the node) or at its reference surface (surface to surface; the offset of solids turns with the shell);
        with it ``CONSTRAINT RATIO`` is an error; nodes outside the ``POSITION TOLERANCE`` (surface to surface, by default a tenth of the mean diagonal of the main faces) are not tied (their number is in the report), it counts from face to face, with the thickness of the shells at each place, unless ``NO THICKNESS`` is given; chains of ties, closed ones too (opened by penalties, with a line in the report), nodes tied twice and
        the pairs that the general contact leaves out: :mod:`~crashproof.explicit.tie_groups`, :doc:`constraints`
    * - ``*BEAM SECTION`` on ``B31``, ``PIPE31`` (``RECT``, ``CIRC``, ``PIPE``,
        ``BOX``, ``I``, ``L``, ``TRAPEZOID``, ``HEX``, ``ARBITRARY``), ``*TRANSVERSE SHEAR STIFFNESS``
      - :class:`~crashproof.explicit.fibre_beam.FibreBeam` with the default
        section points of Abaqus/Explicit or the numbers of the last data line
    * - ``*BEAM GENERAL SECTION`` on ``B31`` (``GENERAL`` and the shapes above;
        linear)
      - :class:`~crashproof.explicit.beam.Beam` with the mean axial strain of twist; an elastic
        :class:`~crashproof.explicit.fibre_beam.FibreBeam` with ``I12``, or when centroid or
        shear centre lie off the line of the nodes
    * - ``*BEAM SECTION`` and ``*BEAM GENERAL SECTION`` on ``B32``
      - :class:`~crashproof.explicit.quadratic_beam.QuadraticBeam`
    * - ``*SHEAR FAILURE`` (constant or Johnson-Cook), ``*DAMAGE INITIATION`` (``JOHNSON COOK``, or
        ``DUCTILE`` with one failure strain) with a small displacement at failure, on beams
      - ``failure`` of the beam: the points fail at once (:doc:`beams_springs`)
    * - ``*SOLID SECTION`` on ``T3D2``
      - :class:`~crashproof.explicit.truss.Truss`, area `A_0 L_0/L`
    * - ``*FASTENER`` (``ELSET`` of ``CONN3D2`` connectors or ``REFERENCE NODE
        SET``, listed surfaces, ``RADIUS OF INFLUENCE``, ``WEIGHTING METHOD``,
        ``UNSORTED``), ``*FASTENER PROPERTY``, ``*CONNECTOR SECTION``
        (``CARTESIAN`` [+ ``CARDAN``/``ROTATION``/``EULER``], ``BUSHING``
        approximated), ``*CONNECTOR BEHAVIOR`` with ``*CONNECTOR ELASTICITY``
        (linear), ``*CONNECTOR DAMAGE INITIATION`` (``FORCE``, uncoupled or with
        ``*CONNECTOR POTENTIAL``, components 1-6), ``*CONNECTOR DAMAGE EVOLUTION``
        (``MOTION`` ``LINEAR``/``EXPONENTIAL``, ``ENERGY``; ``AFFECTED
        COMPONENTS``, default the components of the initiation)
      - :class:`~crashproof.explicit.fastener.Fasteners`,
        :class:`~crashproof.explicit.fastener.FastenerLaw`
        (:doc:`fasteners`); the connector nodes stay as
        free massless nodes
    * - ``CONN3D2`` in no ``*FASTENER``: ``*CONNECTOR SECTION`` with ``CARTESIAN``,
        ``CARDAN``, ``ROTATION``, or ``CARTESIAN`` with one of the other two;
        ``AXIAL`` with both nodes at one place, without damping; orientation at the first node; ``*CONNECTOR BEHAVIOR`` with linear
        ``*CONNECTOR ELASTICITY`` and ``*CONNECTOR DAMPING`` (``COMPONENT=``, one
        constant value; components not given are free)
      - :class:`~crashproof.explicit.connector.Connectors` (*A mass on a connector* below).
        Sections with the same type, constants and axes are one block.
        Errors with the name: every other connection type (``AXIAL`` between nodes at different places, ``JOIN``, ``BUSHING``,
        ``PROJECTION CARTESIAN``, ``EULER``, ``FLEXION-TORSION``, ...), another orientation at
        the second node, coupled, nonlinear, rigid or temperature-dependent data, structural
        damping, plasticity, friction, stops, locks, damage, failure, reference lengths.
        Ignored with a reason: a section without ``BEHAVIOR``
    * - ``*ROTARY INERTIA`` at a node of a ``CONN3D2`` (three equal values)
      - :class:`~crashproof.explicit.connector.PointInertia`
    * - ``*PRE-TENSION SECTION`` (Abaqus/Standard only)
      - error with the routes: :class:`~crashproof.explicit.pretension.PretensionSection`
        or a Standard preload handed over by :mod:`crashproof.explicit.handover`
        (:doc:`explicit_initial_state`)
    * - ``*CONTACT`` (``ALL EXTERIOR`` or surface pairs, ``*CONTACT PROPERTY
        ASSIGNMENT``), ``*CONTACT PAIR``, ``*SURFACE INTERACTION``,
        ``*FRICTION``, ``*COHESIVE BEHAVIOR``
      - :class:`~crashproof.explicit.contact.Type25`,
        :class:`~crashproof.explicit.contact.Type7`,
        :class:`~crashproof.explicit.cohesive_contact.CohesiveContact`
        (penalty contact for Abaqus' kinematic or penalty contact:
        approximated); ``*FRICTION`` on a contact pair with the incremental
        (stick/slip) friction ``iform=2``, as Abaqus' elastic-slip penalty
        friction: the default viscous form cannot hold a tangential load at
        rest and halved the slip load of the bolted joint; ``*FRICTION`` of the
        general contact sticks with the normal stiffness of the pair and damps
        the elastic slip (:mod:`~crashproof.explicit.increment_penalty`, "Friction")
    * - ``*OUTPUT`` with ``*NODE OUTPUT``, ``*ENERGY OUTPUT``, ``*ELEMENT
        OUTPUT`` (fields)
      - :func:`~crashproof.explicit.from_abaqus.agent_output_from_abaqus`:
        history interval, node probes (``U``, ``V``, ``RF`` per node set), ``ALLIE``, ``ALLKE``, ``ALLPD`` of element sets, ``CFT`` of a surface
        (sum of the contact forces on its nodes),
        field interval; also with several processes, there without ``CFT``


Limits
------

Errors (not reproduced): user materials (``*USER MATERIAL``; the coupon
solver runs ccf3d), anisotropic or orthotropic solid materials, composite
``SC8R`` sections, ``*SHEAR FAILURE`` on shells and solids, damage initiation criteria other than
those above (``FLD``, ``MSFLD``, ``MK``, ...), damage tables with temperature
or field columns, tabular softening, ``MAXS`` cohesive initiation, viscous
regularisation of cohesive laws, analytical rigid surfaces, ``*CONTACT
EXCLUSIONS``, cohesive behaviour without stiffnesses, more than one step,
temperature-dependent elastic or plastic data (first line used,
approximated), thermal expansion, ``*TRANSFORM``,
``*PARAMETER``, ``SPRING1``, ``SPRING2``, ``DASHPOT1`` and ``DASHPOT2``,
nonlinear dashpots, beams other than
``B31``, ``PIPE31`` and ``B32`` (``B31OS``, ``B32OS``, ``PIPE32``), ``SECTION=ELBOW``,
``THICK PIPE``, nonlinear and tapered general sections, damage evolution of beams over larger displacements, added beam inertia, connector types
and options other than those above (plasticity,
friction, damping, stops, derived components, ``MOTION`` or ``PLASTIC MOTION``
initiation, tabular softening), BEAM-MPC fasteners, ``C3D10`` (unless
``c3d10='tet10m'``), and every keyword not listed above.

``*RELEASE``, an Abaqus/Standard keyword that Abaqus/Explicit refuses, is read as released ends of
``B31``, ``PIPE31`` and ``B32`` elements (:doc:`beams_springs`).

``ROTARY INERTIA=ISOTROPIC`` of beam sections is approximated by the inertia of the section; the default ``EXACT`` has one
inertia for each axis in Abaqus and one for all axes here (:doc:`beams_springs`, with the effect on vibrations).

Beams and trusses take part in the general contact with their edges, as round bars with the circle around the section (reported as an
approximation); their nodes do not touch faces, which Abaqus checks too.

Contact on tetrahedra and wedges: general contact (``ALL EXTERIOR``) takes
their exterior faces, and element-based surfaces their listed faces, with the
penalty stiffness `K S^2/V` of the face and its element; each of the four
triangles of a ten-node face has `K S^2/(V/8)`, the volume of its
sub-tetrahedron (:func:`~crashproof.explicit.tetpenta.face_stiffness`).

General contact uses :class:`~crashproof.explicit.contact.Type25` with ``penetration_jump='shift'`` and
``crossing='passage'``, which keep the energy when shells fold (:doc:`contact`), with the stiffness, the damping and the friction of Abaqus/Explicit 2021 (``istf=8``, measured in small runs), and an :class:`~crashproof.explicit.edge_contact.EdgeContact` for the edges.
``jump_shift = False`` and ``crossing = 'normal'``, set on the contact before the solver is made, give the laws of TYPE25 with the same shared stiffness; the energy of a pair that jumps is then limited, not kept.
Without further options the free borders of the shells take part, not the folds. This is what Abaqus/Explicit 2021 does: 16 pairs of folded and flat
plates that can touch only with their edges move exactly as with ``PERIMETER EDGES`` (``verif/crash/edge_contact``). The documentation of release 2025
gives another default, folds from 40 degrees and secondary edges from 30 degrees, followed during the run; for a deck of such a release write the option
into the deck. ``*SURFACE PROPERTY ASSIGNMENT, PROPERTY=FEATURE EDGE CRITERIA`` is mapped for the whole domain: ``PERIMETER EDGES``, ``NO FEATURE EDGES``,
``ALL EDGES``, an angle, a secondary angle or ``ALL REMAINING EDGES``, ``ORIGINAL`` and ``CURRENT``. A criterion of a single surface is
reported and not used, ``PICKED EDGES`` is refused. ``CONTACT INCLUSIONS`` of two different surfaces has no contact edge to edge (reported).
``model_from_abaqus(..., contact_edges=False)`` reads a deck without it.

Deleted elements take their faces and edges out of the general contact, and no new border appears beside them: a crack has no edges that touch other
edges. A fold that takes part stays as long as one of its flanks. The nodes stay as free masses that hit the faces which are left, unless ``NODAL EROSION=YES``. This is what the
Abaqus 2021 Interactions Guide says ("Modeling surface erosion") and what small runs show (:doc:`explicit_verification`). ``EdgeContact(new_borders=True)``, the default of
the class outside of the reader, does make the new borders. ``ALL EXTERIOR`` takes the outer faces of the undeformed solids only, as in Abaqus; faces that appear inside a solid do not take part.

The contact points of the nodes on free borders lie half a thickness inside the shell and the borders are round bars between them, as in Abaqus/Explicit. A node between shells of several thicknesses has the smallest one. Nodes and borders share the capacity of the nodes with the borders (:doc:`contact`). The fraction of ``*CONTACT DAMPING, DEFINITION=CRITICAL DAMPING FRACTION`` is read
where the interaction is the global property of the general contact; 0.03 without it. Two plates that overlap by less than half a thickness pass each other, as in Abaqus. The nodes beside a deleted element are not on a border in this sense: their contact points stay at the nodes, which Abaqus shows too.

A tie whose main shell is thicker than twice the offset (`t/2` of the main shell above the distance of the two surfaces) is pinned outside of the secondary node. Such a tie took 563 J of plastic work in a small run, 164 J in Abaqus, and this is not explained. The nine ties of the F-28 fuselage section
(DOI 10.5281/zenodo.7724227, CC-BY-4.0) are not of this kind: the offset is larger than `t/2` by 0.05 mm at least.

Approximations to keep in mind when comparing with Abaqus: the hourglass
controls ``COMBINED`` and ``VISCOUS`` of C3D8R (crashproof's own
coefficients), those of S4R other than the default (the default is taken) and the scale factors of ``*SECTION CONTROLS``, Gauss integration through the thickness of homogeneous
sections and the Gauss rule of the plies of composite sections, penalty contact
instead of the kinematic contact pairs, the increment (element-by-element estimate times 0.9, not
Abaqus' estimate), the per-element form of the mass scaling, the rate term
of Johnson-Cook (previous increment's plastic strain rate), the bulk
viscosity of ``PIPE31`` and that of all line elements and shells in plastic flow (:ref:`line-bulk-viscosity`, :ref:`shell-bulk-viscosity`), the drill penalty of shells
after a large stretch (it keeps the area and thickness of the start), the contact thickness of shells in general
contact (Abaqus scales it back where it is large compared with the facet, to
20-60 % of the facet edge or diagonal lengths depending on the element; the
reader caps a facet at 0.6 times the largest height of the triangles at its corners, which small runs show on squares, triangles, a rectangle
and, within 5 %, on skewed quadrilaterals).

Ties surface to surface in Abaqus. The small decks of ``verif/crash/fuselage_drop`` push tied plates that then move as one
body. With ties node to surface Abaqus/Explicit 2021 and crashproof give the velocity of the impulse over the mass (within 1e-3).
With ``TYPE=SURFACE TO SURFACE`` (Abaqus/Explicit takes node to surface without ``TYPE``) the plates of Abaqus are 3 % too slow for one tie 5 mm apart, 26 % for a chain of two ties and
70 % if a node is tied twice, and the total energy ``ETOTAL`` drifts. The crashproof ties keep momentum and energy in
all these cases. The first two numbers come from mass that Abaqus adds to the main nodes: each gets the absolute value of its weight times the secondary mass, and with negative weights
these are more than the secondary mass. ``model_from_abaqus(tie_added_mass=True)`` repeats it and gives both curves within 0.1 %. Nodes tied twice
get more than this rule in Abaqus, and an inertia that it books as constraint work (``ALLCW``, :doc:`fuselage_drop`); its size is not explained.

How the two types differ was measured with the small scenes of ``verif/crash/tie_average`` (:doc:`constraints`). Surface to surface, each secondary node follows an average of the main surface under its
faces, and the whole offset turns with it where rotations are free; node to surface, it follows the point below it, and the pin is at the face of the main shell. The thin clips of a small crush model take 10 % less plastic work with the first
(:ref:`the small model <small-ties>`). One difference is left: a node to surface tie of a node beside the border of the main surface takes the weights of the border in Abaqus, crashproof extrapolates.

Large decks. ``verif/crash/fuselage_drop/run_drop.py`` runs a drop-test deck with the compiled kernels, restart files, a status line and the curves
for a comparison. It searches the contact by distance (``rebuild_every=0`` of :class:`~crashproof.explicit.contact.Type25`), since a search in a model of
150,000 shells takes as long as 20 increments. The comparison of such a run with Abaqus is on the page :doc:`fuselage_drop`.

Verification: ``verif/crash/abaqus_reader`` (decks written there, run by both
codes), :doc:`explicit_verification`. Single S4R and C3D8R elements agree with
Abaqus within 4e-2 on forces and 7e-3 on energies; the cantilevers and the
cohesive and Hashin elements of the earlier verifications within 2e-2; the
rigid-cap impacts within 2.4e-2 (steel, Simpson rule; the plastic
dissipation was 0.13 high with trapezoidal weights) and 5.4e-2 (composite with
damage, transverse shear stiffness from the plies; 6.7e-2 with 5/6) on the impactor and
the internal and kinetic energies, while its damage energy differs by up to 0.23 during the run and 0.03 at the end; the DCB within 1e-2 on the
energies and 3e-3 on the peak force; three columns of C3D4, C3D10M and C3D6
struck by rigid plates with their mass on the reference node within 4.2e-2
on the displacements and 1.6e-2 on the energies
(``verif/crash/abaqus_followup``). The coupon decks
give the same model through both readers, bit for bit over 20 increments.

A mass on a connector
---------------------

A seat with its occupant is often a point mass on a ``CONN3D2`` spring. The spring stands on the reference node of a distributing coupling,
and both of its nodes have the same position. ``SPRINGA`` cannot do this, because its force acts along the line between the nodes. The rule of the connector, from the
Abaqus 2021 Elements Guide and confirmed with two-node runs of Abaqus/Explicit 2021:

- the components of ``CARTESIAN`` are measured along three axes that start as the orientation of the section (global without one) and turn
  with the **first** node of the element. The rotation of the second node has no influence;
- a component without elasticity or damping carries no force;
- with three equal stiffnesses and nodes at one place the axes drop out: an equal spring in all directions;
- ``AXIAL`` measures the distance `l` of the nodes. From the same place, `l_0 = 0`, its force `k l` along the line is `k (x_b - x_a)`: the equal
  spring again, and an orientation has no effect;
- the rotations of the first node are active. A first node without rotary inertia, coupling or rigid body is refused, by Abaqus and here. So the
  point mass is the second node, and the reference node of the coupling the first one.

The coupling has no mass at its reference node: force and moment of the connector go to the coupled nodes, and the time step counts their masses.
Abaqus integrates connectors implicitly, crashproof explicitly, so a stiff connector on light nodes can set the increment here and not there;
with the stiffness of a seat cushion it is far from it. Damped connectors therefore agree to first order in the increment only.

Seats of one row often stand on the same nodes of the floor. Abaqus/Explicit 2021 gives nodes of `k` distributing couplings more mass, about `0.327 (k - 1)`
of their own; its manuals do not mention it. The number comes from the kinetic energy at the start: 0.3265 for two strips under three seats, 0.3266 for a fuselage section with 30
seats, where it is 7.8 kg of 3889 kg. The total mass in the status file does not contain it. A coupling that shares no node adds nothing to the translation. ``model_from_abaqus(coupling_added_mass=True)``
repeats this mass; by default the model keeps its own. In the two strips the velocity of the reference node farthest out then differs from Abaqus by
about 6 % of its range (rms) in place of 36 %. The rest looks like more rotary inertia, for which no rule was found.

Gravity acts on the point mass. ``*NODE OUTPUT`` of its node writes ``A``, ``V`` and ``U``. The run folder has one interval for all histories, the
smallest of the ``*OUTPUT, HISTORY`` requests. The work of the connectors is part of ``ALLIE`` (Abaqus puts the viscous part into ``ALLVD``);
``Connectors.history()`` and the run folder give force and stretch of each connector. Restart files work. The device-time mode covers the connector but not
distributing couplings, so a model with both is refused there with the name of the coupling, and the automatic choice falls back to the
increment on the host. A decomposed run refuses connectors.
