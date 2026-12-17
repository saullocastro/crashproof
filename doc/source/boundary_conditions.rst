Boundary conditions
===================

The solver has one kind of boundary condition: prescribed translations of
nodes, `u = A(t) \bar{u}_1`, integrated as in :eq:`ei-presc`. There are no
nodal loads, no rotational degrees of freedom and no contact. The
conditions of the coupon decks are reduced to this form when the model is
built, in :func:`.model_from_deck`.


Kinematic coupling with fixed rotations
---------------------------------------

In the coupon decks each grip is a surface of the specimen coupled to a
reference point by ``*Coupling`` with ``*Kinematic``: the coupled
translational degrees of freedom of the surface nodes follow the rigid
motion of the reference point,

.. math::
    :label: bc-kc

    \boldsymbol{u}_k = \boldsymbol{u}_{RP} + (\boldsymbol{R}_{RP} -
    \boldsymbol{I}) (\boldsymbol{X}_k - \boldsymbol{X}_{RP}),

with the rotation `\boldsymbol{R}_{RP}` of the reference point. In these
decks all three rotations of both reference points are fixed, the bottom
reference point is clamped and the translations of the top one are
prescribed, with the shortening along the loading axis applied through the
smooth-step amplitude. With `\boldsymbol{R}_{RP} = \boldsymbol{I}`,
:eq:`bc-kc` reduces to `\boldsymbol{u}_k = \boldsymbol{u}_{RP}` for each
coupled direction: every coupled translation of a surface node is
prescribed, with the value and amplitude of the reference point. The
reference point itself carries no mass and no element, and it is dropped
from the model.

The force on the reference point is the sum of the reactions
:eq:`ei-reaction` of its surface nodes, which :func:`.model_from_deck`
registers as a node group named after the reference point set;
:meth:`crashproof.solver.Solver.history` returns it as ``RF_<name>``, and the
mean displacement of the nodes as ``U_<name>``.

:func:`.model_from_deck` checks the assumptions of this reduction and raises
``NotImplementedError`` if a reference point has a free rotation, if a
coupled translation of a reference point has no boundary condition, or if an
amplitude other than a smooth step from `(0, 0)` to `(T_A, 1)` is used.
Boundary conditions on node sets that are not reference points are applied
to those nodes directly.

A coupling whose reference point may rotate, or is loaded by a force instead
of a displacement, needs the rigid-body equations of the reference point and
is outside the scope of the solver.
