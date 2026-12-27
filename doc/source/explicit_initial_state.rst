Initial state and imperfections
===============================

A thin-walled structure rarely starts as the perfect, stress-free shape of
its drawing. Forming leaves thickness changes, plastic strains and residual
stresses; manufacturing and handling leave shape deviations; and the
collapse load of a wall that buckles depends strongly on both. Two modules
set up such a start: :mod:`crashproof.explicit.initial_state` for stresses,
strains and thicknesses, and :mod:`crashproof.explicit.imperfection` for the
geometry.


Initial stresses, strains and thicknesses
-----------------------------------------

:class:`~crashproof.explicit.initial_state.InitialState` holds what the
OpenRadioss initial-state cards give: ``/INISHE`` and ``/INISH3`` for
4- and 3-node shells (thickness, equivalent plastic strain, stresses per
point in the element frame or in global axes, resultants), ``/INIBRI`` for
solids, and ``/INISTA``, a state file written by an earlier OpenRadioss run
(``/STATE`` keywords) with nodal coordinates and thicknesses. It is read by
:func:`~crashproof.explicit.initial_state.read_initial_state` and applied in
two steps, because part of it changes the model and part the solver state:

1. :func:`~crashproof.explicit.initial_state.apply_to_model`: thicknesses and
   coordinates, before the solver is built (so that the masses, time steps
   and contact thicknesses see them);
2. :func:`~crashproof.explicit.initial_state.apply_to_solver`: stresses,
   plastic strains, resultants and internal energy of the element blocks,
   then the initial accelerations from the internal forces of the
   pre-stress.

:func:`~crashproof.explicit.from_radioss.solver_from_radioss` does both for a
deck that carries such cards. In the other direction,
:func:`~crashproof.explicit.initial_state.state_from_solver` and
:func:`~crashproof.explicit.initial_state.write_inishe` turn the state of a run
into cards, so a preload or forming step can be the start of a second
analysis; a pre-stressed plate continued this way agrees with OpenRadioss
(:doc:`explicit_verification`).


Hand-over of a preloaded state from an implicit run
---------------------------------------------------

A bolted joint is tightened slowly and then crashed fast: the preload is a
static problem, the crash a dynamic one. :mod:`crashproof.explicit.handover`
starts the explicit run from the state of an implicit (static) run without a
transient. The state travels in a *crashproof state file* (HDF5, or ``.npz``
with the same dataset paths for writers without h5py such as ``abaqus
python``): node identifiers and displacements (velocities optional), solid
stresses in global axes, shell stresses at the section points (global axes,
or the Abaqus default shell axes), beam resultants in the beam axes, the points
of the fibre beams and of the quadratic beams (at both integration points), force and area of the trusses, plastic strains, and the
adjustment and force of each pretension section. The format table is in the module documentation; it is the format an implicit code such
as ``structfea`` writes for crashproof.

:func:`~crashproof.explicit.handover.apply_state` makes the deformed
configuration of the state the reference of the explicit model (as Abaqus
``*IMPORT, UPDATE=YES``; ``model.u_offset`` keeps the displacement for
output) and sets the element state when the solver is set up; the initial
accelerations then include the internal forces of the state, so a static
state starts at rest. Pretension sections restart locked
(``mode='locked'``, ``delta0`` from the file). Contact forces are not part of
the state (Abaqus does not import them either): the contacts are evaluated
on the imported geometry at ``t = 0`` and enter the initial accelerations
(:func:`~crashproof.explicit.initial_state.initial_accelerations`; before,
they were left out and a state clamped through contact started with the
clamping force unbalanced, 0.9 mJ of kinetic energy in the bolted joint).
A state written by crashproof carries the penetrations of its own penalty
contacts and restarts at rest; a state of an implicit run with another
contact law (Abaqus/Standard) has no penetration, and the clamping is lost
until the penalty contacts have penetrated (bolted joint: 10 000 to 6 180 N),
hence the force-controlled settle after such a hand-over with a version 1
file. Format version 2 (below) carries the contact state and removes the
settle step. Stick friction
forces are not carried and start at zero; the hourglass forces of the
one-point shells are (``elements/shell/hourglass``), and so are the stresses of the physical stabilisation of
:class:`~crashproof.explicit.shell4.ShellQEPH` (``elements/shell/stabilisation``). The state holds the velocities of
the current time, so that a moving
structure goes on as in the uninterrupted run, except for the viscous hourglass forces of the first increment.
:func:`~crashproof.explicit.handover.state_from_solver` writes the state of a
crashproof run in the same format, and refuses a state that the format cannot hold
(forces of springs, fasteners and cohesive interfaces, deleted elements, damage;
use a restart file then); a beam or solid bolt preloaded in
crashproof, written and started again, stays at rest (kinetic energy below
:math:`10^{-9}` of the internal energy, force drift below
:math:`2\cdot 10^{-5}`), and so does a beam pressed on a plate through a
contact (``tests/test_pretension.py``) and the bolted lap joint (kinetic
energy :math:`10^{-7}` of the internal energy, bolt force drift
:math:`5\cdot 10^{-6}`).

The Abaqus/Standard route: ``verif/crash/pretension/extract_abq.py``
(``abaqus python``) writes the ``.npz`` state of the last increment of the
preload step (``U``, shell ``S`` at the section points, beam ``SF``/``SM``,
pretension node ``U1`` and ``TF1``, and per contact pair and secondary node
``COPEN``, ``CNORMF`` (magnitude and direction), ``CPRESS``, ``CNAREA`` with
``*CONTACT OUTPUT`` requested in the deck);
:func:`~crashproof.explicit.handover.state_from_abaqus_npz` reads it.

**Contact state (format version 2).** A group ``contact/<pair>/`` per contact
pair holds the secondary node identifiers, their signed gap (Abaqus ``COPEN``
sign, negative for an overclosure) and, recommended, their normal force
(``CNORMF``), optionally the normal, pressure and area, main facet and its
local coordinates. The gap alone is not enough: with a penalty or augmented
contact the force follows from the stiffness of the code that wrote the
state, and the importing code has another one. When the file has the force,
:func:`~crashproof.explicit.handover.apply_state` gives every secondary node
of a matching :class:`~crashproof.explicit.contact.Type7` an initial contact
offset :math:`p_{imp}`: its pairs act with the penetration :math:`p + p_{imp}`,
:math:`p_{imp}` solved per node so that the elastic force of the Type7 law,
:math:`\sum_j k_{0,j} g_j q_j / (g_j - q_j)` with :math:`q_j = p_j + p_{imp}`,
equals the force of the file at :math:`t = 0`. The offset stays while the node
is in contact and is dropped when it leaves (at zero force, so without work);
it is a fraction of the penalty penetration, far below the gap. Its elastic
energy at :math:`t = 0` is booked in ``ALLCT``, as the strain energy of the
imported stresses is the initial ``ALLIE``, so the energy balance holds from
:math:`t = 0`. Groups are matched to contacts by their ``secondary`` and
``main`` attributes (the reader names a ``*CONTACT PAIR`` contact
``'SECONDARY/MAIN'``), else by name, else by their nodes. A file with gaps
only uses the overclosure with crashproof's own penalty (a warning: it does
not give back the clamping force of another code). :class:`~crashproof.explicit.contact_extra.Type24`
starts like TYPE25 (below). Type11 and cohesive contacts
start as with a version 1 file, with a warning, because the format cannot
describe their state:

* Type11 acts between two edges. Its force belongs to an edge pair and is split
  over the two nodes of each edge by the position of the crossing point, and a
  node collects the forces of all its edges, so node forces do not give back the
  pair forces. It needs a group with one row per secondary edge: the two node
  numbers, the normal force and the friction force. The offset of
  Type7 could then be used as it is, since both have the same force law.
* A cohesive contact carries tractions through the separation from the geometry
  at its set-up, and the hand-over sets the model up on the deformed geometry: the
  separations and tractions start at zero, and the bond is whole. It needs, per
  secondary node, the separation in the local axes, the damage variables of the
  law and whether the node is still bonded, and an initial separation in
  :class:`~crashproof.explicit.cohesive_contact.CohesiveContact`.

Friction starts from the tangential nodal forces of the file (``force_t``, global
axes, Abaqus ``CSHEARF``) when it has them and the contact has the incremental
friction (Type24, Type25, Type7 with ``iform=2``): the tangential force is the history of
that law, so a node below :math:`\mu F_n` starts stuck and a node at the limit goes
on sliding. Forces above the limit of the contact are cut to it. Without
``force_t`` friction starts from zero. The accumulated ``slip`` alone is not used
(a warning): it gives neither the force of a stuck node nor whether a node that
has slipped is still sliding.
:func:`~crashproof.explicit.handover.state_from_solver` writes the
``contact/`` groups of the Type7, Type24 and Type25 contacts of a run (round trip). On the
bolted lap joint the Standard state with its contact forces starts with the
plate clamping force of Abaqus and is pulled without a settle step
(``verif/crash/pretension``, ``tests/test_handover_v2.py``).

**Hand-over through a TYPE25 contact** (torch and compiled). Outside a
hand-over :class:`~crashproof.explicit.contact.Type25` ignores initial
penetrations (``inacti`` 0), which would remove the clamping of an imported
state. :func:`~crashproof.explicit.handover.apply_state` therefore lets the
penetrations of the imported geometry act when the file has no contact data
(as for Type7), and otherwise adjusts the gap of every secondary node,
:math:`\Delta g_{s,i} = F_{file,i}/k - (g_s + g_m - d)_{t=0}`, so that the
linear law gives the force of the file at :math:`t = 0`. The adjustment
stays in the gap for the whole run, so the force remains a function of the
distance and a contact that opens and closes conserves energy. On solid faces
a gap is only enlarged; where the own penalty gives more than the force of the
file, the pair keeps the stiffness :math:`F_{file}/p` at its true depth
:math:`p` until it opens, for closing as for opening (with the full stiffness
for closing, as before 2026-12-24, a vibrating pair crept up in force and fed
the vibration). The contact is
symmetric: the nodes of each surface are secondary in one pass, each group is
given to the pass that has its nodes, and nodes that no group lists (the main
surface in a file of a one-sided contact) start without force, otherwise the
clamping would count twice. ``istf = 7`` with contact data is refused
(``tests/test_handover_type25.py``). :class:`~crashproof.explicit.contact_extra.Type24`
has the same law and takes the contact data in the same way
(``tests/test_handover_type24.py``); without contact data it subtracts its
initial penetrations as always and starts unclamped, with a warning.

With a one-sided file the second pass of TYPE25 therefore starts just at touch,
without force: it resists closing from the first increment and has nothing to
release on opening. In a locked bolted joint loaded in shear, where the plates
tilt, this changes the bolt tension and with it the slip load, although the
friction force is the friction coefficient times the normal force at every
stage. Bolted lap joint of ``verif/crash/pretension``, mean bolt tension over the
slip (Abaqus 9913 N):

============================================== ======== ================== ===========
start of the pull                              TYPE25   TYPE25, first pass Type7
============================================== ======== ================== ===========
contact forces of the (one-sided) file         10220 N  10051 N            10046 N
the same, contact stiffness x 4                10118 N  --                 10021 N
own penetrations, bolt force held for 1 ms     9512 N   9986 N             9988 N
the same, contact stiffness x 4                9800 N   --                 --
============================================== ======== ================== ===========

With one pass TYPE25 gives the tension of Type7, so the difference is that of
the two-pass penalty contact, and it falls as the penalty stiffness grows. The
penetration-jump law, the time step and the gap adjustment change the tension by
less than 5 N. When the slip load of a joint matters, use
``Type25(..., one_sided=True)`` (the first pass only) or Type7 for the clamped
pair, or a stiffer TYPE25.

Geometric imperfections
-----------------------

An imperfection is a field of nodal displacements added to the coordinates
``X0`` of the model before the solver is built
(:func:`~crashproof.explicit.imperfection.apply_imperfection`). The fields are

* scaled linear buckling modes
  (:func:`~crashproof.explicit.imperfection.linear_buckling_modes`,
  :func:`~crashproof.explicit.imperfection.mode_imperfection`,
  :func:`~crashproof.explicit.imperfection.combine_modes`), computed with the
  implicit finite element library ``structfea`` on a shell model of the
  same mesh, thicknesses, elastic constants and boundary conditions, under a
  reference load;
* measured or given fields
  (:func:`~crashproof.explicit.imperfection.measured_field`,
  :func:`~crashproof.explicit.imperfection.field_from_ids`), e.g. from a
  surface scan mapped to the nodes;
* simple triggers: a smooth dimple
  (:func:`~crashproof.explicit.imperfection.dimple`) and sinusoidal fields
  (:func:`~crashproof.explicit.imperfection.sine_field`).

Fields are scaled by their largest nodal amplitude
(:func:`~crashproof.explicit.imperfection.scale_field`), usually a fraction of
the wall thickness. The lowest buckling mode is the classical choice for a
lower bound of the collapse load; a dimple or a sine field reproduces a
designed trigger. On a square steel tube in axial crush (40 mm wide, 120 mm long,
1 mm wall, 12,288 shells) the first force peak fell from 55.9 kN for the
perfect tube to 52.5 kN with the first buckling mode at 0.1 of the
thickness, 48.4 kN at 0.5 of the thickness, and 51.1 kN with a dimple of
0.5 of the thickness. An imperfection study belongs to any thin-walled
analysis whose first peak is a result.
