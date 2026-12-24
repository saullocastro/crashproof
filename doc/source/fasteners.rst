Fasteners and bolt pretension
=============================

Point fasteners: spot welds and rivets with failure
---------------------------------------------------

:class:`~crashproof.explicit.fastener.Fasteners` joins two or more surfaces
(shell sheets) at points given by coordinates, independent of the meshes, as
the mesh-independent fasteners of Abaqus (``*FASTENER`` with connector
elements). For each fastener the positioning point is projected on the
closest surface (closest point, fastener normal :math:`n` = normal of that
facet) and the line along :math:`n` gives the fastening points on the other
surfaces, sorted along :math:`n` (or in the order given, Abaqus ``UNSORTED``).
Each fastening point is attached to the nodes of its surface near it by a
distributing coupling, with the weights of the Abaqus surface-based coupling:
per facet a participation factor 1 (all nodes inside the radius of
influence), 0 (none inside) or :math:`(r_{infl} - r_{min})/(r_{max} -
r_{min})`, times the tributary nodal area of the facet, times the radial
factor of the weighting method (uniform, linear, quadratic, cubic). The point
follows the weighted centre of its cloud and the finite rotation of the cloud,
updated with the mid-increment spin and the Hughes-Winget formula; a force and
moment at the point go to the cloud nodes as the bolt-pattern distribution
:math:`F_n = \hat w_n (F + (T^{-1}\hat M)\times r_n)` of the Abaqus Theory
Manual. Consecutive fastening points are joined by a connector (one per
layer), a ``CARTESIAN`` connection whose frame turns with the first point:
:math:`u = E(x_b - x_a) - E_0(x_{b0} - x_{a0})`, local 3 the normal.

:class:`~crashproof.explicit.fastener.FastenerLaw` gives the connector the
stiffness :math:`k_s, k_s, k_n` (and optionally :math:`k_r, k_r, k_t` on the
relative rotation) and force-based failure: damage starts when
:math:`(\langle F_n\rangle/F_{n,max})^a + (F_s/F_{s,max})^b \ge 1` on the
effective forces (the Abaqus coupled force criterion with a
``*CONNECTOR POTENTIAL``, and the usual spot-weld criterion). After that the
equivalent force :math:`\bar F` decays with the equivalent motion
:math:`\bar u = |u|` from its value at initiation: linearly to zero over
:math:`\Delta u_f`, along the exponential law of Abaqus, or linearly over
:math:`2G/\bar F_0` (energy form: area :math:`G` under the softening branch).
These are the responses that Abaqus/Explicit 2023 computes for an elastic
connector with ``SOFTENING=LINEAR``, ``EXPONENTIAL`` and ``TYPE=ENERGY``; they
were measured on single connectors because the User's Guide describes the
exponential and energy forms differently (``verif/crash/fastener``).

Damage can also start on the moments (``mr_max`` on the bending moment
magnitude, ``mt_max`` on the torsion moment) and evolve on any set of the six
relative motions (``motion``, e.g. the rotation of component 4 for a
moment-based initiation), with the same softening forms. Only the
``affected`` components are degraded; as in Abaqus (``AFFECTED
COMPONENTS``, default: the components of the initiation criterion, which is
what the reader passes), the others stay elastic, so a fastener that fails in
tension keeps its bending stiffness. At :math:`d = 1` the connector is removed
when all its components with a stiffness are affected (the ``FastenerLaw``
default ``affected='all'``). Checked on single ``CARTESIAN, ROTATION``
connectors against Abaqus/Explicit (moment or force initiation, linear,
exponential and energy softening on the rotation, default and listed affected
components; ``verif/crash/fastener/compare_rot.py``). The energy released by
damage (of the affected components) goes to ``ALLDMD``; the work of the connector to ``ALLIE``; the run folder gets the
force, damage and failure of each connector.

The fastener has no mass, so it cannot limit the time step through a
fictitious mass. Its time step uses the effective masses of the coupled nodes
seen by a force (:math:`(\sum \hat w_n^2/m_n)^{-1}`) and by a moment (largest
eigenvalue of the rotational compliance of the cloud), with the lever arm of
the fastening points, plus by default the element eigenvalue bound of the
shells at those nodes: it bounds the exact critical step of the connector and
does not collapse when the sheets are refined, as the step of a spring with
its own small mass would. A spot weld therefore gets the stiffness one would
give an Abaqus connector.

The Abaqus reader maps ``*FASTENER`` with its ``*FASTENER PROPERTY``,
``*CONNECTOR SECTION`` and ``*CONNECTOR BEHAVIOR`` (elasticity, damage
initiation and evolution) to these blocks (:doc:`explicit_abaqus_decks`).
Not reproduced: ``ATTACHMENT METHOD`` other than face to face, structural
coupling (cloud rotations in the coupling), search-zone fasteners without
listed surfaces, ``BEAM`` MPC fasteners, connector plasticity, friction and
damping, and the internally computed default radius of influence of Abaqus
(crashproof takes the largest of the fastener radius and the distance to the
farthest node of the projection facet: give the radius explicitly).

Bolt pretension
---------------

A :class:`~crashproof.explicit.pretension.PretensionSection` preloads a bolt
and then hands it over to the crash phase, as the prescribed assembly loads
of Abaqus/Standard (Analysis User's Guide 34.5.1, ``*PRE-TENSION SECTION``).
The section cuts the fastener into two parts and gives the cut one degree of
freedom, the tightening adjustment :math:`\delta` (shortening positive):

* :class:`~crashproof.explicit.pretension.ElementCut`: beams, trusses and
  springs, the section at the last node of the element, normal from the first to the last
  node (the Abaqus convention for truss and beam elements);
* :class:`~crashproof.explicit.pretension.SurfaceCut`: a solid bolt cut by a
  surface given by its nodes; the *underlying* elements are those given or
  those whose centroid lies on the side opposite to the normal;
* :class:`~crashproof.explicit.pretension.FastenerCut`: a
  :class:`~crashproof.explicit.fastener.Fasteners` connector, whose normal
  force becomes :math:`k_n (u_3 + \delta)`.

The section nodes are duplicated for the underlying elements (ghost nodes
:math:`x_g = x_m + \delta n`, :math:`v_g = v_m + \dot\delta n`, same
rotations); the ghost masses and forces go to the masters, so the nodal
masses are those of the uncut model, and the force carried across the cut is
:math:`T = -\sum_g f_g\cdot n`. The run has two phases:

1. load control, :math:`t < t_{lock}`: a preload force :math:`F(t)` acts on
   :math:`\delta`, integrated as a degree of freedom with the mass of the
   section nodes, :math:`M_\delta \ddot\delta = F - T - \alpha
   M_\delta\dot\delta`, so that :math:`T \to F` (the Abaqus ``*CLOAD`` on
   the pre-tension node). ``damping_ratio`` sets :math:`\alpha` from the
   stiffness of the cut (:math:`EA/L`, spring or connector stiffness, one
   layer of solids). Damp the structure too during this phase
   (:class:`~crashproof.explicit.damping.RayleighDamping` or
   :class:`~crashproof.explicit.damping.DynamicRelaxation` with ``tstop =
   t_lock``), so that the preload ends in a static state;
2. lock, :math:`t \ge t_{lock}`: :math:`\dot\delta = 0` (``*BOUNDARY,
   FIXED`` on the pre-tension node); the bolt is an ordinary deformable part
   and its force changes with the loading of the joint.

``mode='adjust'`` prescribes :math:`\delta(t)` instead (``*BOUNDARY`` on the
pre-tension node) and ``mode='locked'`` starts locked at ``delta0`` (the
hand-over of a state preloaded elsewhere, :doc:`explicit_initial_state`).
The work of the adjustment :math:`\int T\,d\delta` enters ``ALLWK``, so
``ALLKE + ALLIE = ALLWK`` holds through the preload. The run folder gets the
force across the section, the applied force, the adjustment and its work
(``<name>_force``, ``_target``, ``_delta``, ``_work``). Sections are attached
with :func:`~crashproof.explicit.pretension.add_pretension` before the solver
is built; they go in front of the damping objects in ``model.walls``.

As in Abaqus the normal stays that of the initial geometry; the error of a
bolt that rotates by :math:`\theta` is a misfit :math:`\delta \sin\theta`
across the cut (micrometres). Section nodes may not be slaves of rigid
bodies, RBE2 or ties, nor have prescribed motions; contacts keep the master
nodes.

Products and keywords (from the manuals read on hpc12 and the public
OpenRadioss Reference Guide): ``*PRE-TENSION SECTION`` is an Abaqus/Standard
keyword; Abaqus/Explicit 2023 stops on it ("THE PRE-TENSIONSECTION KEYWORD IS
NOT AVAILABLE IN Abaqus/Explicit"), so the Abaqus route to a preloaded crash
run is a Standard preload and an import (``*IMPORT``) or the crashproof
hand-over, and :func:`~crashproof.explicit.from_abaqus.model_from_abaqus`
reports the keyword as an error that names both routes. OpenRadioss has
``/PRELOAD`` (a ``/SECT`` cutting solid elements; force or stress from
``Tstart``, with the element stiffness reduced at ``Tstart`` and restored by
``Tstop``) and ``/PRELOAD/AXIAL`` (sets of beams ``/PROP/TYPE3``, ``TYPE18``,
trusses ``TYPE2`` and springs ``TYPE4``, ``TYPE13``, ``TYPE23``; force
``Preload f(t)`` ramped along ``f``, stiffness reduced during the preload and
reset at its end, ``Damp`` 0 to 1). Their mapping is in
:doc:`explicit_radioss_decks`.
