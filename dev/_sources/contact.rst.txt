Penalty contact
===============

The contact interfaces follow the OpenRadioss interfaces of the same type
numbers. All are penalty methods with shell thickness offsets (the gap of a
shell segment is half its thickness on both sides of the mid-surface),
Coulomb friction and a contact time step that enters the increment.

* :class:`~crashproof.explicit.contact.Type7` (``/INTER/TYPE7``): secondary
  nodes against a main surface, with the non-linear penalty of the Radioss
  Theory Manual, `F_n = k_0\, g p / (g - p)`, which stiffens as the gap `g`
  closes (`p` the penetration), viscous contact damping and the viscous or
  incremental friction forms. By default the penetration, normal and
  weights of a quadrilateral segment are blended over its four centre
  sub-triangles as OpenRadioss does, which matters for which way a wall
  folds when a node sits near a diagonal of a flat impactor
  (:ref:`explicit-conventions`). A secondary node listed more than once is used
  once, with a warning (each copy would add its own penalty force); the same
  holds for the node group of TYPE24.
* :class:`~crashproof.explicit.contact.Type25` (``/INTER/TYPE25``): symmetric
  node-to-surface contact between two surfaces or self-contact of one, with
  a linear penalty, optional edge-to-edge contact, a side memory per node
  (a node that crossed a shell mid-surface in one increment is pushed back,
  not through) and a stiffness blend after a sudden deep penetration, so
  that such an event creates no force jump (it does create or lose stored
  energy, see below). The automatic self-contact of a crush analysis.
* :class:`~crashproof.explicit.contact_extra.Type11` (``/INTER/TYPE11``):
  edge-to-edge contact between line sets (beams, trusses, springs, shell
  edges).
* :class:`~crashproof.explicit.contact_extra.Type24` (``/INTER/TYPE24``):
  general penalty contact with the gap, stiffness and penetration rules of
  that interface.

* :class:`~crashproof.explicit.edge_contact.EdgeContact`: edges of shells, solids, beams and trusses with a memory per pair of edges, for use
  beside a node-to-surface contact; the edges of the general contact of Abaqus decks.

Segments of eroded elements are switched off (``Idel``). The search is a
sort-based spatial hash rebuilt with a margin; the closest segment of each
node is a scatter minimum and the nodal forces are summed by sorting the
contributions and a segmented sum, so the result does not depend on the
order of the operations (:func:`~crashproof.explicit.contact.box_candidates`,
:func:`~crashproof.explicit.contact.segmented_sum`).
A node far away from the rest or a few very large segments and long edges do not
make the search expensive: the few large ones are kept in a list beside the
grid, and long edges are searched apart
(:func:`~crashproof.explicit.contact.edge_candidates`).
The node-to-segment projections of the candidate pairs (about 1.6 kB of
temporaries per pair) are evaluated in chunks of ``contact.CHUNK`` pairs
(262,144), which bounds the memory of large models without changing a bit of
the results: on the 30,744-shell crash tube (728,000 TYPE25 candidates) the
peak memory of a CPU run falls from 2.8 to 1.2 GB.

**Solid faces in TYPE25 and TYPE24.** The contact with a solid face is one sided: a node
below its plane, down to half the face size `l`, is pushed out along the
normal. The face must be in front of the node
(:func:`~crashproof.explicit.contact.in_front`): the node projects on it, or
lies beside its border by at most `0.01\,l` (nodes flush with the border stay
in contact while the parts strain), and its penetration is the depth below the
plane. At an edge shared with a neighbour of the same surface the node may lie
in the wedge below a concave edge (a facetted hole), where it projects on
neither face; at a free border or a sharp convex edge it may not. Until
2026-12 a node up to `l/2` beside the face counted as penetrating by its lateral
distance; with ``penetration_jump=False`` that destroyed the energy balance of
two pressed blocks (error of 19 % to more than 100 % of the work, now below
0.4 %; ``tests/test_contact_beside.py``, ``tests/test_handover_type25.py``).
TYPE24 follows the same rule. It also keeps the face that a node is in contact
with at any depth; that face is released when the node is beside the border of
the surface, and kept, with the depth below its plane as the penetration, when a
node deeper than `l/2` slides past an edge shared with a neighbour.

**One or two passes in TYPE25.** By default the nodes of each surface are
checked against the segments of the other one. ``one_sided=True`` (torch and
compiled; not an OpenRadioss option) keeps the first pass only, the nodes of
``surf1`` against ``surf2``, as TYPE7 does. Use it to continue a state of a
one-sided contact whose clamping force matters
(:doc:`explicit_initial_state`), with the finer mesh as ``surf1``: nodes of
``surf2`` are then free to pass through ``surf1``.

**Penetration jumps of TYPE25.** When the selected segment of a node changes
(another segment of a fold, a thicker or thinner shell, a deleted segment),
its penetration can grow or fall by more than the normal motion of the
increment. The default law (``penetration_jump=True``, as OpenRadioss)
blends the stiffness so that the force does not jump; the stored energy
`\tfrac12 k p^2` still grows at a jump without normal work and is lost at a
drop. On the composite crash tube with time-step deletion the two did not
cancel (contact residual ALLCT minus stored, damping and friction energy
about -1.7e4 mJ at 1 ms). ``penetration_jump='shift'`` (off by default,
torch and compiled) moves the part of a jump or drop that is not normal
motion into a shift ``s`` of the penetration reference: the force acts on
``e = p - s``, and the stiffness keeps its value. ``e`` follows from the energy
balance of the increment: the change of the stored energy equals the work
of the nodal forces, with the closing displacement `c_0` along the pair of the
previous increment and `c_1` along the present one,

.. math::
    \tfrac12 k\,(e_1^2 - e_0^2) = \tfrac12 k\,(e_0 c_0 + e_1 c_1)
    \quad\Rightarrow\quad
    e_1 = \tfrac12 c_1 + \sqrt{\tfrac14 c_1^2 + e_0\,(e_0 + c_0)} .

For a constant normal this is `e_0 + c_1`; when the normal turns or jumps (a node
between the walls of a fold, near an edge or near a mid-surface) it still
neither creates nor loses energy. Losses remain where a pair ends with `e > 0`. After a drop the
gap of the node is extended by the drop (at most by the largest gap of the
interface and by twice the typical one, since the candidate search adds this to its reach for all nodes) so that the pair
is kept until ``e`` returns to zero by normal motion; a pair without force
keeps no side memory
(``penetration_jump='shift'`` of
:class:`~crashproof.explicit.contact.Type25`, ``tests/test_contact_jump_shift.py``). This rule was derived for this
solver; OpenRadioss has no such option.

A pair without history, a node found inside the thickness of another shell,
starts with the force of its closing displacement alone in both laws: shells
that start inside each other's thickness keep this overlap without force, and
only a further approach is resisted.

**Two sources of energy in folding shells.** Both come from the default laws of
TYPE25 and both can be switched off
(``penetration_jump='shift', crossing='passage'``).

* *False crossings.* A node in contact remembers the side of its segment, and
  the sign of the product of two segment normals carries the side to the next
  segment. At a fold of more than 90 degrees this product is negative for the
  two walls of one fold, so a node that only moves from one wall to the other
  counts as one that passed the mid-surface: its penetration becomes gap plus
  distance, and the force points the wrong way. ``crossing='passage'`` asks for
  the passage itself, a change of the side within the relative displacement of the
  increment (``tests/test_contact_crossing.py``).
* *A ratchet.* A pair found at a depth `p` has a stiffness below `k` in the
  default law. Closing by `\delta` adds the force `k\,\delta`, and opening
  by `\delta` takes only the reduced stiffness times `\delta` away. The stiffness
  grows from `k_0` to `k_1` with every small vibration, and the stored energy
  by `\tfrac12 p^2 (k_1 - k_0)` without work. ``'shift'`` has one stiffness.

In a drop test of a fuselage section (152,000 shells, energy of the impact 5.0e10 in the unit of the deck) both runs were continued from
the same state at 42 ms, when the frames begin to fold. To 57 ms the default laws gave out 5.4e8, 1.1 % of the energy of the impact, and
the other two took up 1.2e7. The pairs of the default laws also fed stiff vibrations of single nodes at the joints of
the struts; the elements book such vibrations with a second-order error, so the energy balance drifted too. The two laws cost 1 to 2 ms
of the 74 ms of an increment (8 threads).

**Smallest gap of a contact pair.** TYPE7 has a smallest gap (``gap_min``): the thickness of the main surface but at most half its shortest edge, or a tenth of that edge where the main
surface has no thickness. On rigid faces it is often more than the half thicknesses, and a plate of 1 mm touches a rigid ground of 10 mm elements 0.5 mm early. The report of the Abaqus reader names both numbers
for a ``*CONTACT PAIR``.

**Friction and angular momentum.** The friction forces act on the node and on the segment, a gap apart and without the couple of this distance. Linear
momentum is kept to round-off; the angular momentum changes by the moment of the friction force over the gap.

**Which segments of its own surface a node ignores.** In self-contact a node ignores the segments of its connected mesh that are nearer than a limit in the initial
configuration, by default twice its gap and the largest gap of the whole surface. One thick part then hides contacts between thin ones. ``exclusion='pair'`` of
:class:`~crashproof.explicit.contact.Type25` (torch and compiled, off by default) takes twice the gap of the pair instead.

**Sheets on both sides.** The nodes of a sheet between two others change their segment from one neighbour to the other. The remembered side is
"above the sheet below"; until 2026-12 it went along with the product of the normals, the node counted as behind the sheet above, had the penetration gap
plus distance and was pushed through that sheet. Stacks of three and more sheets gained many times their kinetic energy, and a smaller increment did not help. The
side now goes to a segment without a common node with the last one only with a node that is behind the plane of its last segment. Contact on one side of each
sheet has not changed by a bit; a tube crushed by three quarters of its length has not either, crushed further, with folds pressed on folds, it takes 3 % more
internal energy. The rule holds for both laws of jumps with ``crossing='normal'`` and for TYPE24; ``'passage'`` never had the fault.

A node still touches one sheet at a time. Its own force turns round at the change, so a stack asks more of the time increment than two sheets do.
``verif/crash/contact_stack/laws.py``: sheets of 24 x 16 shells, 5 mm, 1.6 mm steel, meet with 8 mm/ms. Largest kinetic energy / least contact energy over the
kinetic energy at the start:

.. list-table::
    :header-rows: 1
    :widths: 28 18 18 18 18

    * - Sheets, nodes
      - default, element step 0.9
      - default, nodal step 0.9
      - default, nodal step 0.67
      - ``'shift'``, ``'passage'``, element step 0.9
    * - 3, in line
      - 1.40 / -0.49
      - 1.00 / 0
      - 1.00 / 0
      - 1.00 / 0
    * - 3, moved in the plane
      - 1.00 / 0
      - 1.00 / 0
      - 1.00 / 0
      - 1.00 / 0
    * - 4, in line
      - 4.67 / -4.42
      - 1.37 / -0.43
      - 1.00 / -0.02
      - 1.37 / -0.40
    * - 4, moved in the plane
      - 1.02 / -0.07
      - 1.00 / 0
      - 1.00 / 0
      - 1.00 / 0

Before, the default law had a least contact energy of -0.2 to -44 in these twelve runs and kinetic energies up to 20 times that at the start, where the runs were stopped. *In line* is the worst case: all nodes lie above each other and touch in the same increment. Which law for which
model:

* Radioss decks: the default, with the nodal step (``model.dt_nodal = 'interface'``) that their reader sets;
* Abaqus decks: the reader sets ``'shift'`` and ``'passage'`` with a stiffness that follows the increment. The ``ALLCT`` of all stacks of
  ``verif/crash/contact_stack/stack.py`` stays positive (:doc:`explicit_verification`);
* models made by hand: for stacks and for folds that are pressed together ``penetration_jump='shift', crossing='passage'``, and ``dt_nodal='interface'`` or a smaller ``dt_factor``.

**Contacts of few increments.** The stiffness `E t` of thin shells gives two sheets with nodes in line `\omega\Delta t = 1.1` at the increment of the elements: the
contact is stable, but lasts 2.6 increments, and what comes back depends on where in the increment it began. A mass on such a spring keeps 0.70 to 1.44 of its energy, 0.90 to
1.11 for `\omega\Delta t = 0.8`, 0.97 to 1.03 for 0.4 (``laws.py bounce``). Many nodes average this out, nodes in line do not. ``ALLCT`` has it, the energy balance does not.

The energy balance of two sheets in line is wrong for another reason: it ends up to 21 % too high, depending on the increment (OpenRadioss has a similar error on such sheets). The sheets are not inside each other's gap at the start, and no
energy is created. The impact leaves the mesh vibrating near its highest frequency, and there the kinetic energy at full increments contains a term of the increment
(:doc:`energies`). Without this term the total stays within 0.15 %. A factor of 0.67 on the increment brings the error to 2 %.

**Contact that gives out energy.** The energy balance hides a contact that creates energy: its forces and their work agree, the kinetic energy grows by what ``ALLCT``
loses. A penalty contact holds stored energy and dissipates, so its energy cannot be negative. Every history row of
:class:`~crashproof.explicit.agent_output.AgentOutput` therefore compares the energy of each contact with the largest energy of the model so far (kinetic plus internal, or the external work). Below
-5 % it warns once for each contact, with name, time and size, and writes the event ``contact_energy`` (:class:`~crashproof.explicit.contact_audit.ContactWork`,
``contact_work_limit``). The energies are those that the row reads anyway. The limit comes from the 395 contacts of 37 test
files of the repository, looked at in every increment. Contacts that give their stored energy back stay above -1e-5, the default law with its jumps above -0.5 %. Contacts of few increments reach -1 to -4 %: layers of
sheets that are pressed together at 40 m/s, 0 with a third of the increment, and small stacks with the nodal step. What is known as trouble lies below: a penalty too stiff for the increment at -22 % and -99 %, the
stacks before the repair at -0.2 to -44 times the energy at the start. Energy that a TYPE7 holds in nodes that penetrate at the start may come back; the set-up warns about such nodes. In a large model a fault in one place is a small share: the false crossings
of the fuselage above gave out 1.1 % of its energy. ``contact_work_limit=0.01`` finds such a one.
What to do: a smaller increment first (``dt_factor``, ``dt_nodal='interface'``), then the two energy-keeping laws, then :class:`~crashproof.explicit.contact_audit.ContactAudit` for the cause. Some energy created by
a contact stays unseen when its friction and damping dissipate more; the audit separates them.

**Where does the contact energy come from?**
:class:`~crashproof.explicit.contact_audit.ContactAudit` answers this for a run:
the energy created and given out by cause (false crossings appear as *jump* or
*other segment*, the ratchet as *stiffer*), by pairs of parts, and the largest single
events with node, segment, penetrations and stiffness.

**Contact edge to edge.** Two sheets can cross with their edges while no node comes near a face: nodes against segments then see nothing, and the
sheets pass through each other. :class:`~crashproof.explicit.edge_contact.EdgeContact` holds them. It differs from the edge pass of
TYPE25 (``iedge``) and from TYPE11 in three points:

* *The memory belongs to the pair*, not to one of its edges, because both partners change when a contact point slides along a border. A pair that
  ends at the end of an edge gives its stored energy, friction force and side to the nearest pair that has a node of each of its edges.
* *The side is kept.* The pair knows on which side of each other the edges were, and pushes them back after a passage. The gap of two free borders that
  meet head-on is zero, because the thickness acts along the normal of the shell only; there the pair begins with the passage.
* *The energy is kept*: the elastic penetration follows from the energy balance of the increment, as with ``penetration_jump='shift'``, with the energy
  taken from other pairs in the balance. What cannot be kept is the last increment of a pair: its force acts over the whole increment, also when the pair opens within it. The
  stiffness of a pair is therefore limited so that a contact takes about ten increments, or six between two free borders (``stfac_mdt``). In a model where light plates hit with
  0.2 of their thickness per increment this lowers the error of the energy balance from 23 % to 0.3 %.

Free borders take part by default. Folds take part from the angle ``angle`` between the normals of their two segments (``angle2``: secondary
edges, which touch primary ones only). After an erosion the edges are taken again, so that new borders take part (``new_borders=False``: they do not, as in Abaqus/Explicit). Edges with a common node, edges
of one mesh closer than twice their gap in the initial configuration and edges that a tie joins are left out. Two parallel borders are left to the nodes
of the surface contact. The class runs in torch and compiled, and compiled also in the device-time mode of one process (:ref:`compiled blocks <compiled-general-contact>`);
in a decomposed run every process evaluates it whole.

In small models against Abaqus/Explicit 2021 (``verif/crash/edge_contact``) two open channels that fall crosswise on their free edges pass
through each other without edges (mean displacement of the upper one 14.4 of 15 mm); with them it is 4.95 mm, in Abaqus 5.26 mm.

**A stiffness that follows the increment.** The stiffness `E t` of a shell face has no relation to the increment. A light plate with large elements that hits a stiff ground gets
in its first increment more force than it can carry and flies off with energy that nobody gave. ``Type25(istf=8)`` and ``EdgeContact(increment_penalty=True)`` take the stiffness
from the nodal masses, the increment and the frequency of the elements at the contact (:mod:`~crashproof.explicit.increment_penalty`), in three steps:

* *Allowed eigenvalue.* A pair may raise the highest eigenvalue of its elements by a tenth, or up to `0.76/\Delta t^2` if they are further from the limit.
* *Capacity of a node.* Half of the stiffness that brings one mass of an element to that eigenvalue: `0.38\,m/\Delta t^2` for soft elements, less for elements close to their own limit.
  The frequency contains the shape and the Poisson ratio.
* *Sharing.* A face takes what its nodes carry at the place of the contact, and all pairs at a node, those of its faces and borders included, share its capacity. Many nodes on one light face
  therefore push it no harder than one node may. The shares follow in every increment when pairs come and go, and the energy of a pair stays when its stiffness changes.

Plates touch for four or five increments only, so it matters how a pair begins. In Abaqus it has its shared stiffness from the first increment on; ``first_touch='shared'`` does this, with a look at the new pairs before the stiffnesses are shared.
With the stiffness of a pair alone, the default of models made by hand, two plates that fall flat on each other meet 2.6 times too hard in the first increment. ``viscous_penalty=True`` lets the stiffness follow the linear bulk viscosity of the shells
(0.06 in most decks, where nothing changes). The reader of Abaqus decks sets both.

The speed after such a contact depends on the place of the touch within the increment: overlapping plates leave with -106 to 93 mm/s of 5000 in Abaqus when the gap is changed by less than the way of one increment. Compare means over such starts, not single
runs (``verif/crash/contact_border/phase.py``).

The law was measured in Abaqus/Explicit 2021 with the contact forces of single nodes (``verif/crash/contact_force/pairs.py``). Its manuals give the idea and the damping, 3 % of critical, but not the numbers. The reader of
Abaqus decks sets it; everything else keeps `E t`. In the device-time mode the
increment of the same step comes from the device (:ref:`compiled blocks <compiled-general-contact>`). The increment that counts is the one that the model would take by itself. An increment that is cut, given in ``solver.step(dt)``, or shared with other designs of
a batch does not change the stiffness (:func:`~crashproof.explicit.increment_penalty.nominal_increment`); ``istf=7`` follows the same rule.

Friction follows the same source (``verif/crash/friction``): the tangential stiffness of a pair is its normal one, the limit is the friction coefficient times the elastic normal force, and the elastic slip is damped like the normal direction.
The other laws keep a tangential stiffness that is twice the normal one, and no damping. A plate that lands with a sideways velocity sticks for a moment and springs back: in Abaqus with 341 mm/s on average, here with 350, with the former rule 249.

With this law a plate that hits an elastic target still leaves it 6 to 11 % faster than in Abaqus (:doc:`explicit_verification`). The stiffness of the pairs is not the reason, since it agrees there;
the reason is not known.

**Border nodes inside the shell.** A node on a free border acts as a ball around the node, so the shell seems half a thickness wider than it is. ``Type25(istf=8, border='inside')`` puts the
contact point of such a node `t/2` inwards from its borders (:mod:`~crashproof.explicit.border_points`). The point hangs on the four nodes of its facet with their shape functions: on a flat corner of a facet of 10 mm
with `t = 1` mm the weights are 0.903, 0.047, 0.047 and 0.002. It moves by at most half of the facet, the node keeps its own mass for the stiffness, and it returns to the node when the facet is deleted. The Abaqus 2021
Interactions Guide documents the shift and its limit ("Contact controls for general contact in Abaqus/Explicit"); the weights, the place at corners and the mass are observed
(``verif/crash/contact_border/probe.py``, about 55 borders). The reader of Abaqus decks sets it, all others keep the ball around the node.

**Free borders as bars.** ``EdgeContact(border='inside')`` goes with it: a free border is a round bar of radius `t/2` between the contact points of its two nodes, so its surface ends where the shell ends. Nodes and borders of one
sheet then have the same outline. A node touches a facet up to the true border, and beyond it the bar. Two flat plates that overlap by less than half a thickness pass each other, as in Abaqus. A border that leans by 45 degrees touches
another one 0.146 mm (`t` = 1 mm) before the mid-surfaces meet, in Abaqus 0.149 mm; with the thickness along the normal only it was 0.354 mm. The bar is observed (``verif/crash/contact_border/borders.py``); that
borders do not extend past the perimeter is documented. The forces go to the nodes with the transposed weights, so momentum, moment and power are exact. The pairs run in the same kernels; before them the motion of the
border points is copied, and after them their forces are spread.

What is left: at a node with three borders Abaqus gives the whole force to the node, here it has the weights of the point. In a shell whose thickness changes, Abaqus interpolates the contact thickness over
the facet between its nodes; here each facet has its own, and the nodes the smallest of their facets (``Type25(node_thickness='min')``). A corner that meets a border beside it is a node against the bar, not a pair of edges.

**One capacity for nodes and borders.** Where two shells overlap, a border node on a face and the two borders beside it are the same touch. ``EdgeContact(partner=NAME)`` shares the capacity
of the nodes with the :class:`~crashproof.explicit.contact.Type25` of that name, so that the touch does not count twice. The reader sets it.

Which interface: TYPE25 for self-contact of folding thin walls (it handles
edges and nodes that pass a mid-surface); TYPE7 for an impactor or a
secondary node set against a surface, and to reproduce decks written with
it; TYPE24 for decks that use it; TYPE11 when beams or free shell edges hit
each other. A rigid wall replaces any of them where the obstacle is a plane,
cylinder or sphere. The penalty stiffness of a node may shorten the
increment through the contact time step; the stiffness scale factor of the
card is the first thing to check when it does.

The contact time step of a pair, `2/\omega` with `\omega^2 = k (1/m_s +
1/m_m)`, and the contact damping take the masses of the two sides from
:func:`~crashproof.explicit.rigid.contact_masses`: the nodal masses, except
at the massless nodes of a rigid body (all its mass on the master: the Abaqus
``*RIGID BODY`` with a ``*MASS`` on the reference node, an OpenRadioss
``/RBODY`` with massless secondary nodes or the mass on the card), which
would give a zero step. Such a node gets a share of the body,
`\min(M/n, (1/M + d^2/J_{min})^{-1})` (`n` nodes of the body, `d` the
distance of the node from its centre; the rotational term only while the
rotations are free), after the rule of the OpenRadioss nodal time step for
rigid bodies (the stiffness reported to the main node, checked with the mass
of the body). Rigid-body nodes that carry mass keep it, so those models are
unchanged; the compiled TYPE25 takes the same masses. The secondary nodes of
a :class:`~crashproof.explicit.tied.TiedType2` give their mass to the main
nodes and keep none; when they enter a contact (a skin tied to a solid, then
hit) they get the effective mass of the tie, `(\sum_j H_j^2/m_j)^{-1}` over
the nodes of their main segment (shape functions `H_j`), which is exact for
the lumped masses: the contact force at the node goes to the main nodes as
`H_j F`, and the node moves with `\sum_j H_j a_j`. A tied skin whose nodes
coincide with the block nodes then moves as the same skin merged onto the
block (``tests/test_contact_masses_tied.py``); before, the time step fell to
zero. The contact masses are formed on the device without synchronisation
(the rigid-body shares once, in the first, eager increment), so they also run
on CUDA and inside the CUDA graphs of the device-time mode
(``tests/test_contact_masses_cuda.py``).


References
----------

- Hallquist, J. O., Goudreau, G. L. and Benson, D. J. (1985). Sliding
  interfaces with contact-impact in large-scale Lagrangian computations.
  Computer Methods in Applied Mechanics and Engineering, 51(1-3), 107-137.
  https://doi.org/10.1016/0045-7825(85)90030-1
- Benson, D. J. and Hallquist, J. O. (1990). A single surface contact
  algorithm for the post-buckling analysis of shell structures. Computer
  Methods in Applied Mechanics and Engineering, 78(2), 141-163.
  https://doi.org/10.1016/0045-7825(90)90098-7
- Lumelsky, V. J. (1985). On fast computation of distance between line segments.
  Information Processing Letters, 21, 55-61.
  https://doi.org/10.1016/0020-0190(85)90032-8
- Belytschko, T. and Neal, M. O. (1991). Contact-impact by the pinball
  algorithm with penalty and Lagrangian methods. International Journal for
  Numerical Methods in Engineering, 31(3), 547-572.
  https://doi.org/10.1002/nme.1620310309
