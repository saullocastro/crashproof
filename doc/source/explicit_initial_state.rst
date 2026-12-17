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
