Reading OpenRadioss decks
=========================

The general solver was written to run the models of OpenRadioss, an open
source explicit code widely used for crash, and to compare its results with
that code time history by time history. A model is therefore usually built
from an OpenRadioss deck: a starter deck ``NAME_0000.rad`` (mesh, parts,
properties, materials, constraints, interfaces) and an engine deck
``NAME_0001.rad`` (end time, time-step control, output).


Two layers: reader and builder
------------------------------

:func:`crashproof.radioss.read_starter` reads a starter deck in block format
into a :class:`~crashproof.radioss.RadiossDeck`: numpy arrays for nodes and
elements, dictionaries for the other keywords, with the card fields stored
under the names of the Reference Guide, in the units of the deck. The field
layouts are those of the card tables of the Radioss Reference Guide. Keywords that the
reader does not parse are kept as text and reported with one
:class:`~crashproof.radioss.RadiossWarning` per keyword name, so nothing is
dropped silently; modules that need such a keyword parse its text block
themselves. :func:`crashproof.radioss.read_engine` reads an engine deck. The
reader parses all 81 starter decks of the public OpenRadioss QA tests.

:func:`~crashproof.explicit.from_radioss.model_from_radioss` turns the deck
into a :class:`~crashproof.explicit.model.CrashModel`: one element block per
``/PART``, the materials, failure models, rigid bodies, boundary conditions,
initial velocities, imposed motions with their functions, loads, gravity,
added masses, rigid walls, contact interfaces, initial state, mass scaling
and the engine settings. Its Notes are the authoritative list of what is
mapped and how. The model keeps what it needs to write OpenRadioss-like time
histories in ``model.radioss``
(:class:`~crashproof.explicit.from_radioss.RadiossInfo`): the deck, the block
of each part, the rigid bodies, walls and interfaces by identifier, the
``/TH`` requests and the notes on approximations made.
:func:`~crashproof.explicit.from_radioss.solver_from_radioss` builds the
solver and applies the initial state of the deck.

A typical run::

    from crashproof.explicit.from_radioss import model_from_radioss, solver_from_radioss

    model = model_from_radioss('BOX_0000.rad')          # engine deck BOX_0001.rad found next to it
    solver = solver_from_radioss(model, device='cuda')
    solver.run()
    print(solver.E)

Several modules also read their own keywords from a deck, for models built
partly by hand: :func:`~crashproof.explicit.rwall.rwalls_from_deck`,
:func:`~crashproof.explicit.rwall_shapes.rwalls_shapes_from_deck`,
:func:`~crashproof.explicit.spring.springs_from_deck`,
:func:`~crashproof.explicit.pressure.ploads_from_deck`,
:func:`~crashproof.explicit.damping.damping_from_radioss`,
:func:`~crashproof.explicit.sections.sections_from_radioss`,
:func:`~crashproof.explicit.contact_extra.read_type11_card`,
:func:`~crashproof.explicit.contact_extra.read_type24_card`,
:func:`~crashproof.explicit.admas.admas_to_added_mass` and
:func:`~crashproof.explicit.initial_state.read_initial_state`.


Strict mode and defaults
------------------------

By default (``strict=True``) any keyword or option that would change the
mechanics and is not reproduced raises :class:`NotImplementedError`: an
element formulation without a block, a material law or failure model not
listed, a sensor on a load, a moving skew, a time window of an imposed
motion. With ``strict=False`` they are reported as warnings and listed in
``model.radioss.unsupported``; the run is then a different model, and the
list says how.

The thickness of a shell is that of its element card, else that of the property. ``Thick`` of
``/PART`` is a *virtual* thickness: by the Reference Guide it counts for the gap of the interfaces
only, so a part can touch as if it were thicker or thinner without a change of its mass, its
section or its contact stiffness. A note in ``model.radioss.notes`` names each part that has one.

Flags left at 0 in a deck take the value of ``/DEF_SHELL`` or
``/DEF_SOLID``, else the default that the OpenRadioss starter of the
verification release prints for them (e.g. ``Ishell 1``, ``Ish3n 2``,
constant thickness, radial return for ``Iplas``, the default hourglass
coefficients). Shells with ``N = 0`` (resultant, "global" plasticity) are
integrated with points through the thickness instead, 3 for
``/MAT/PLAS_JOHNS`` (what the OpenRadioss starter itself switches to) and 5
for elastic parts; the model notes record it.


.. _explicit-conventions:

Conventions reproduced as options
---------------------------------

Some results of OpenRadioss depend on algorithmic choices that the
documentation does not describe and that reproduce its runs
(:doc:`explicit_verification`). They are reproduced so that a
comparison can be one to one, and most are options, so that the solver's
own, cleaner variant stays available. ``radioss_conventions=True`` (the
default of the builder) selects them where a block offers them.

.. list-table::
    :header-rows: 1
    :widths: 30 40 30

    * - Where
      - OpenRadioss convention
      - Option, own variant
    * - plane-stress return of ``Iplas 1``
      - two Newton updates with the slope of the start of the increment
      - ``return_map='radioss'``; ``'converged'`` iterates to convergence
    * - ``Ishell`` 1 and 4 strain increment
      - a second-order correction of the in-plane velocity differences
        (``Ishell 1``) or of the normal strains (``Ishell 4``)
      - ``rotation_correction='radioss'``; ``'full'`` is the exact
        incremental Almansi strain
    * - QEPH hourglass
      - elasto-plastic scaling evaluated at the trial yield state
      - part of :class:`~crashproof.explicit.shell4.ShellQEPH`
    * - shell hourglass energy
      - its time integration as OpenRadioss books it
      - ``hg_energy='radioss'`` of the builder; ``'trapezoid'``. Viscous part:
        ``hg_visc_energy='end'``; ``'trapezoid'``
    * - TYPE7 projection
      - penetration, normal and weights blended over the four centre
        sub-triangles of a segment; a node within the gap of several
        segments receives the force of each
      - ``projection='radioss'`` (default); ``'closest'``
    * - TYPE7 and TYPE25 penalty
      - half the pair stiffness, `k = K/2`; the default contact damping
        of each interface
      - built in
    * - TYPE25 penetration jump
      - stiffness blended after a penetration larger than the closing
        displacement
      - ``penetration_jump`` (``True``); ``'shift'``: energy-conserving
        shift of the penetration reference instead
    * - TYPE25 side of a node
      - carried to the next segment by the sign of the product of the normals
      - ``crossing`` (``'normal'``); ``'passage'``: behind a segment only after passing it, right also at
        folds of more than 90 degrees (:doc:`contact`)
    * - start of the run
      - a cycle 0 with a zero increment gives the viscous forces of the
        initial velocities
      - built in
    * - rigid-wall output
      - impulses that lag one increment
      - in the time-history writer
    * - conventional mass scaling
      - added per node from a nodal time step
      - added per element (same increment)
    * - strain-rate filter
      - 10 kHz cut-off by default, in deck time units
      - built in

The energies follow the OpenRadioss bookkeeping in the time-history writer
(:doc:`energies`).


Beams and trusses
-----------------

``/BEAM`` with ``/PROP/TYPE3`` becomes :class:`~crashproof.explicit.beam.Beam`
(with the strain-rate term of ``PLAS_JOHNS``), with ``/PROP/TYPE18``
:class:`~crashproof.explicit.fibre_beam.FibreBeam`, and ``/TRUSS`` with
``/PROP/TYPE2`` :class:`~crashproof.explicit.truss.Truss`; materials ``LAW1``,
``PLAS_JOHNS`` and, for the last two, ``PLAS_TAB``. The orientation is the third
node or the vector ``Vx, Vy, Vz`` of the element card. Read from ``TYPE18``: the
predefined sections (``Isect`` 1 to 5 and 10 to 31 of the Reference Guide, with
``NITR``; not 21) and the integration points of the card (``Isect`` 0).
The rotation codes ``wX1`` to ``wZ2`` of both beam properties release the ends of the elements
(:doc:`beams_springs`). ``/FAIL/JOHNSON`` on ``PLAS_JOHNS`` or ``PLAS_TAB`` beams becomes their ``failure``, ``FAILIP`` the
number of failed points that removes a ``TYPE18`` element. Reported as errors: the other ``/FAIL`` options on
beams. Reported as notes: ``/FAIL/JOHNSON`` on elastic beams and ``/FAIL`` on trusses, without effect in OpenRadioss; the temperature term of ``PLAS_JOHNS`` on beams and trusses and
its rate term on trusses, which OpenRadioss does not apply to them (to beams only with ``/HEAT/MAT``). Differences with OpenRadioss, found with runs of single
elements (``verif/crash/connectors/fibre``):

* an element is removed at once, in OpenRadioss its force fades over some tens
  of cycles;
* in ``TYPE18`` beams OpenRadioss gives the shear strain of the twist the sign
  opposite to that of the transverse shear; crashproof uses the sign of the
  kinematics. The two agree unless shear and torsion act together;
* the rate term of ``TYPE18`` beams gives forces in OpenRadioss that do not
  follow the material law; crashproof applies the law of the manual;
* the rate term ``D4`` of ``/FAIL/JOHNSON``: ``TYPE3`` elements in OpenRadioss follow the axial strain rate times the
  element length (the failure time changes with the length at the same strain rate) and leave out the twist.
  crashproof uses the strain rate, as for ``TYPE18`` in tension, where the two agree;
* the shear force of a short element with a released bending rotation: OpenRadioss takes a quarter of that of
  the unreleased element, crashproof condenses the element with its shear stiffness;
* the plastic torque of rectangles is about 18 % lower than in OpenRadioss.


Bolt preload
------------

``/PRELOAD/AXIAL`` (``Set_ID`` a ``/GRBEAM`` or ``/GRSPRI`` group) becomes one
:class:`~crashproof.explicit.pretension.PretensionSection` per element at its
second node, force ``Preload f(t)``, locked at the last abscissa of ``f``;
``Damp`` is used as the damping ratio of the adjustment (1 when blank: the
Reference Guide does not define its meaning). ``/PRELOAD`` on a ``/SECT``
with a node group and a brick group becomes a surface cut with that brick
group as the underlying side and the local ``z`` of ``N1 N2 N3`` as normal
(``Itype`` 2: the stress times the area of the section faces), with the
force ramped smoothly from ``Tstart`` to ``(Tstart + Tstop)/2`` (or along
``Fct_ID``) and locked at ``Tstop``. OpenRadioss reaches the preload
differently, by lowering the element stiffness during the preload and
restoring it at ``Tstop`` (Reference Guide); the history during the ramp
differs, the locked state is the same static preload. Not read: sensors,
``/SET`` groups, truss groups ``/GRTRUS``, moving-frame sections
(:doc:`fasteners`).


.. _explicit-not-supported:

What is not reproduced, and why
-------------------------------

OpenRadioss is distributed under the GNU Affero General Public License. The
solver is implemented from the published papers, the Theory Manual and the
Reference Guide, and its open choices are compared with runs of OpenRadioss.
Where no manual or paper gives a formulation, it is left out, and its effect
is measured with OpenRadioss alone:

* **Drilling stiffness of the shells** (``Idrill = 1``). It is modelled, not
  copied: for ``Ishell 24`` the reader uses the drilling rotations of Zhu and
  Zacharia (1996), the paper that the Theory Manual cites, with the open choices
  settled by runs of OpenRadioss (:ref:`explicit-qeph-drilling`, which gives the
  agreement). ``drilling='off'`` of the builder leaves them out, and a number
  gives the penalty of Abaqus/Explicit instead. For ``Ishell`` 1 and 4 the flag
  is ignored, as OpenRadioss does. The effect of the option was measured by
  running OpenRadioss with ``Idrill`` 1 and
  0 on the same decks: on a crushed QEPH tube the internal energy changes by
  1.7e-3 of its maximum and the force history by 5.9e-3, the mean force by
  +0.19 % and the peak force by +0.06 %; on a plastic plate by 3.1e-2, on a
  distorted element in bending by 6e-2, and a free hourglass element by
  67-80 %.
* **The ten-node tetrahedron** (``/TETRA10``). The Theory Manual describes
  it as the quadratic tetrahedron with four points and a lumped mass on the
  corner tetrahedron; it is read as the composite tetrahedron
  :class:`~crashproof.explicit.tetpenta.Tet10M` with a note (results close
  to the quadratic element in smooth fields, not identical). The node order
  of the card (corners, then the mid-edge nodes of edges 1-2, 2-3, 3-1, 1-4,
  2-4, 3-4, the Abaqus C3D10 order) and its two lines (identifier, then
  ten nodes) were established with probe runs of OpenRadioss
  (``verif/crash/tetpenta/README.md``). ``/TETRA4`` maps to
  :class:`~crashproof.explicit.tetpenta.Tet4` (``Itetra4`` 1000, and 3 with
  the average nodal pressure), ``/PENTA6`` with ``/PROP/SOLID`` to
  :class:`~crashproof.explicit.tetpenta.Penta6`; a part made only of
  degenerated ``/BRICK`` tetrahedra or wedges is split onto them with
  ``degenerated_bricks='split'`` (default: kept as ``Hex8R``, with a note).
* **Stabilisation factors of the HSEPH solid-shell** (``Isolid 15``).
  OpenRadioss scales the stabilisation of this element with factors that its
  manuals do not give. The solid-shell of this solver is verified against
  theory, the one-point hexahedron and the Abaqus continuum shell instead;
  on clamped plates it differs from OpenRadioss by about 21 %
  (:doc:`explicit_verification`).

Some features exist in the solver but are not built from a deck:
:class:`~crashproof.explicit.shell4fi.Shell4FI` (``Ishell 12``), RBE2 and RBE3
elements, the joints of ``/PROP/KJOINT2`` and the cohesive elements with
``/MAT/LAW117``. Add them to the model by hand. ``/SECT`` and ``/STOP`` are
passed over without a warning, because they do not change the mechanics; use
:func:`~crashproof.explicit.sections.sections_from_radioss` and
:class:`~crashproof.explicit.sensors.StopCriteria`.

Further limits, of scope rather than of licence: element formulations
that the reader does not map (``Ishell`` 2, 3 and 12, ``Ish3n`` 30 and 31, fully integrated
and other solids, ``Itetra4 = 1``, the thick-shell ``/PENTA6``), the
temperature terms of the material laws other than ``/MAT/PLAS_JOHNS`` (whose
``m``, ``T_melt``, ``rhoC_p``, ``T_r`` are read, with the ``D5`` of
``/FAIL/JOHNSON``; :doc:`metals`), laws and failure models not listed in
:doc:`features`, the universal joint, the penalty and
spot-weld formulations of TYPE2 (``Spotflag`` 1, 25, 27, 28, 30), the OpenRadioss hierarchy of
kinematic constraints, and everything outside
structural crash: ALE, SPH, airbags and fluids.


References
----------

- Zhu, Y. and Zacharia, T. (1996). A new one-point quadrature,
  quadrilateral shell element with drilling degrees of freedom. Computer
  Methods in Applied Mechanics and Engineering, 136(1-2), 165-203.
  https://doi.org/10.1016/0045-7825(96)01059-6
