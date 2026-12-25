Cohesive elements and cohesive contact
======================================

Cohesive elements
-----------------

:class:`~crashproof.explicit.cohesive.Cohesive8` is an eight-node cohesive
element of zero or finite thickness with two by two points and the bilinear
mixed-mode traction-separation law
:class:`~crashproof.explicit.cohesive.BilinearTractionSeparation`: quadratic
nominal-stress initiation, linear softening and the mixed-mode fracture
energy of Benzeggagh and Kenane (1996) or the power law, with the final
separation made energy-consistent for mixed mode. It corresponds to the
OpenRadioss cohesive brick (``/PROP/CONNECT`` with ``/MAT/LAW117``) and to
the Abaqus COH3D8 with QUADS initiation and BK energy evolution. Use it for
adhesive joints and delamination between layered shells or solid layers;
its time step comes from a Gershgorin bound of the element stiffness, so
very stiff penalties shorten the increment. Between stacked shell layers
with non-matching meshes, the same law is available as a cohesive contact
(:class:`~crashproof.explicit.cohesive_contact.CohesiveContact`, below).


Cohesive (tiebreak) contact between stacked shells
--------------------------------------------------

:class:`~crashproof.explicit.cohesive_contact.CohesiveContact` bonds the
nodes of a secondary surface to a main surface with the penalty
traction-separation law of the cohesive elements
(:class:`~crashproof.explicit.cohesive.BilinearTractionSeparation`), so that
a laminate modelled as one shell layer per ply group can delaminate without
matching meshes or a layer of cohesive elements. It corresponds to Abaqus
``*Cohesive Behavior`` with ``*Damage Initiation, criterion=QUADS`` and
``*Damage Evolution, type=ENERGY`` in general contact (node to surface), and
to the tiebreak contacts of other codes.

* Each secondary node is projected once, at time 0, on its closest main
  segment (the search of :class:`~crashproof.explicit.tied.TiedType2`); the
  bonded point keeps its parametric coordinates (small sliding).
* The initial offset `\boldsymbol\Delta_0` of the secondary node from its
  projection (the half thicknesses `(t_m + t_s)/2` of two shell layers
  modelled at their mid-surfaces) is split into two arms, `t_s/(t_m+t_s)`
  of it carried by the secondary layer and the rest by the main layer, so
  that both bonded points sit on the interface. The arms turn with their
  layers (``offset``):

  - ``'normals'`` (the default when the nodes have no rotational degrees of
    freedom): with the geometric normal of the segments around
    the node (Kirchhoff normal; forces in closed form). Bonds the Kirchhoff
    faces: under transverse shear the faces of Reissner-Mindlin layers slip by
    `(t_s\gamma_s + t_m\gamma_m)/2` without separation. In the impact
    demonstrator this exceeded the shear onset over the whole plate and the
    arms at the clamped edges tilted although the nodes are held; both
    interfaces were damaged everywhere
    (``verif/crash/cohesive_contact/shear_diag.py``).
  - ``'filtered'`` (the default, ``offset='auto'``, when all nodes of both
    surfaces have rotational degrees of freedom): with the nodal rotations of the
    shells without their
    hourglass part (per segment, Flanagan-Belytschko projector, exact for
    linear rotation fields), averaged over the segments around the node; the
    tractions apply moments. Carries bending, transverse shear and rigid
    rotations like the shell director, and is blind to the rotational
    hourglass pattern that the one-point shell restrains only by hourglass
    control. Nodes with prescribed rotations keep their own.
  - ``'rotations'``: with the nodal rotations themselves (the hourglass
    pattern let the layers of the single-leg bending strip separate through the
    arms: load lost).
  - ``'main'``: a rigid link along the main normal (spurious shear
    `(t/2)(\theta_m - \theta_s)` when the layers turn differently).

  An earlier option ``'averaged'`` (mean rotation of the segments) passed the
  strips but damaged the whole plate in the impact demonstrator; it was removed
  (2026-12) and its result files (``*_averaged*`` in
  ``verif/crash/cohesive_contact/results``) are historical.

  The separation `\boldsymbol\delta = \boldsymbol R (\boldsymbol x_s +
  \boldsymbol p_s - \sum_j H_j \boldsymbol x_j - \boldsymbol p_m)` is taken
  in the axes `\boldsymbol R` of the main segment, rebuilt every increment
  (large rotations); it is zero at time 0 (an initial gap or overlap is
  strain-free, like the strain-free adjustment of Abaqus).
* Tractions from the law with the tributary area of the secondary node;
  equal and opposite forces go to the main nodes with the shape functions,
  plus the forces of the rotation of the segment axes and of the normals or the
  moments of the rotations that carry the arms (exact gradient of the work:
  force and moment equilibrium of each pair). In compression the normal penalty acts undamaged and adds no
  damage. A pair is released at full damage and gives no force afterwards.
* The interface is an element block of the solver (``model.blocks``): the
  work of its tractions is in ``ALLIE`` and the dissipated part in
  ``ALLDMD``, as for :class:`~crashproof.explicit.cohesive.Cohesive8` (the
  normal work is split at `\delta_n = 0` when the opening changes sign, exact
  for the switch between the damaged and the undamaged normal stiffness). The
  penalty stiffness `k = A_s \max(E_N, E_S)` of a pair enters the element
  time step through a Gershgorin bound of the mass-scaled stiffness
  `\boldsymbol M^{-1/2}\boldsymbol K\boldsymbol M^{-1/2}`: with the Jacobian
  `\boldsymbol B` of the separation with respect to the nodes it depends on
  (``torch.func``), the row sum at a degree of
  freedom `a` is at most `\lambda_a = k\sum_c |B_{ca}| \sum_b |B_{cb}| /
  \sqrt{m_a m_b}` (masses and rotary inertias), and the pair step is `2 /
  \sqrt{\max\lambda}` over its nodes. For a node between two equal masses it
  is the exact `\sqrt{2m/k}`; on a bonded two-layer strip it is 0.7 of the
  exact critical step. The shells and the penalty contacts act on the same nodes with the
  same masses, so the pair step is `2/\sqrt{\lambda + \lambda_e}` with
  `\lambda_e` the largest element bound `(2/\Delta t_e)^2` of the shells at
  the node plus `2k_I/m_I` of the contacts (``combine_dt``): taking only the
  smaller of the separate steps was unstable on the 1.6 mm impact mesh. With ``dt_nodal`` the nodal time step `\sqrt{2 m_I /
  k_I}` uses `k_I = m_I \lambda_I / 2` (the penalty ties of OpenRadioss enter
  its nodal time step the same way). An earlier estimate that scaled `k` by
  `1 + |\boldsymbol\Delta|^2/l^2` for the lever of the offset was 20 % above
  the exact step on a fine DCB and unstable.

**With a penalty contact.** The layers sit at the contact distance of shell
contacts, so a contact between them would act in compression together with
the cohesive penalty. Pass the contact in ``contacts=``: it then skips the
pairs whose secondary entity has a bonded node of one side of the interface
and whose main entity has a bonded node of the other side, and takes over
when they are released. Contacts with other parts are unaffected. Not
available in the compiled TYPE25 (it falls back to torch when coupled).
A coupled TYPE7 starts the contact of a released node from its penetration
at release (release offset `p_c`, which afterwards only follows the
penetration down; the force acts on `p - p_c`). A pair is released where the
bonded geometry puts its node, which the offset arms can hold up to a tenth of
a millimetre inside the contact gap; without the offset the contact started
there with a finite force and gave back energy it never stored (impact
demonstrator, 1.6 mm mesh: 495 mJ, 5.5 % of the impact energy, by 1.6 ms).
While every pair is bonded the coupled contact changes nothing (bitwise).
Energy balances of such models must include ``ALLCT``.

**Automatic layer contact** (``layer_contact='auto'``, the default since
2026-12; ``layer_contact=False`` switches it off). When the model is built,
an interface between two shell layers (all nodes with rotational degrees of
freedom) with ``t_main`` and ``t_sec`` given and no ``contacts=`` gets this
coupled TYPE7 by itself: secondary nodes of ``secondary`` on the segments of
``main``, constant gap `(t_{main} + t_{sec})/2`, stiffness `E_c t_{main}`
with `E_c` the smallest transverse modulus of the main layer (``E2`` of its
plies, ``layer_modulus=`` to set it), no damping. It is in
``model.contacts`` and ``interface.auto_contact``. Without it released
layers pass through each other and an impactor that touches the top layer
only is no longer stopped once that layer gives way. Abaqus keeps contact
between cohesive surfaces after full damage in the same way. Impact
demonstrator with layer contact and all defaults: rebound, balance within
0.5 % (:doc:`explicit_verification`). Interfaces between solids, or without
the thicknesses, get no automatic contact.

**Points through the thickness of the layers.** Give every shell layer of a
stack at least two points through the thickness (``Ply(..., npt=2)``, with
``LayeredSection(..., rule='gauss')`` the exact elastic bending stiffness of
the ply; or ``npt=3`` with the midpoint rule). A layer of one ply with one
point (``npt=1``) has no bending stiffness: its nodal rotations are held only
by the transverse shear (mean rotation of each element) and the viscous
rotational hourglass control, while the offset arms of the interface turn
with them and load them with moments. In the impact demonstrator (1-point
outer plies) the hourglass energy reached 21 % of ``ALLIE`` at 2.6 ms and
34 % at 10 ms (1.6 mm mesh); on the 2.667 mm mesh (15 % at 2.6 ms) 68 % of it
was the viscous rotational hourglass of intact elements of the two outer
plies, and with two or three points per ply it fell to 3-4 %
(``verif/crash/hourglass``). The one-point layers also
miss the bending stresses at the ply surfaces: the ply damage changes with
the number of points. :class:`~crashproof.explicit.shell4.Shell4` warns at
setup when a section has no bending stiffness.

**Not done.** Large sliding of bonded pairs (the projection is fixed), rate
effects and a compiled path (the OpenRadioss rupture formulations of
``/INTER/TYPE2``, ``Spotflag`` 20-22, see *TYPE2 with rupture* in
:doc:`constraints`).


References
----------

- Benzeggagh, M. L. and Kenane, M. (1996). Measurement of mixed-mode
  delamination fracture toughness of unidirectional glass/epoxy composites
  with mixed-mode bending apparatus. Composites Science and Technology,
  56(4), 439-449. https://doi.org/10.1016/0266-3538(96)00005-x
