# Two-node connectors and a mass on a falling plate

Abaqus/Explicit 2021 (double precision) against `crashproof.explicit.connector`. How to run: head of `two_node.py`, `plate_deck.py`, `plate_compare.py`.

What the two-node runs show (observed, except where the Abaqus 2021 Elements Guide, "Connection-type library", is named):

- `CARTESIAN`: axes from the orientation, turning with the first node (guide). The second node gets no rotations.
- A first node without rotary inertia stops Abaqus with an error.
- `CARDAN`: the moment vector has the component moments as its projections on the three turning axes. The sum along these axes (guide) misses by 17 %.
- `ROTATION`: moment `J^-1 m`, see the notes of `Connectors`. With unequal stiffness this is not the gradient of an energy.
- `PROJECTION CARTESIAN` with unequal stiffness uses other axes than half the relative rotation (9 % off): not mapped.

Largest difference at an increment of 2.5e-5 s, relative to the peak: 1.4e-5 (displacement) and 7e-6 (angular velocity) without damping, 1e-3 with it.
