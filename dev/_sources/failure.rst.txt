Failure, ductile damage and erosion
===================================

Failure and erosion
-------------------

Failure is a wrapper around a material,
:class:`~crashproof.explicit.failure.FailureMaterial`, in the manner of the
OpenRadioss ``/FAIL`` options, which are attached to a material rather than
being part of it. The wrapper accumulates the damage of each criterion at
every point, sets the stress of a failed point to zero and deletes the
element by the ``P_thickfail`` rule of the shells (a failed fraction of the
thickness or of the points). The criteria are

* :class:`~crashproof.explicit.failure.JohnsonCookFailure` (``/FAIL/JOHNSON``):
  failure strain as a function of the stress triaxiality and the strain
  rate (Johnson and Cook, 1985), damage accumulated linearly;
* :class:`~crashproof.explicit.failure.TabulatedFailure` (``/FAIL/TAB1``, to
  which OpenRadioss converts ``/FAIL/TAB``): tabulated failure strain in
  triaxiality, one curve per strain rate, with a damage exponent, a fading
  threshold and an element size regularisation;
* :class:`~crashproof.explicit.failure.BiquadFailure` (``/FAIL/BIQUAD``): two
  parabolas of the failure strain in triaxiality through five calibration
  points (compression, shear, tension, plane strain, equibiaxial);
* :class:`~crashproof.explicit.failure.CockcroftLathamFailure`
  (``/FAIL/COCKCROFT``): the integral of the largest positive principal
  stress over the equivalent strain;
* :class:`~crashproof.explicit.failure.FLDFailure` (``/FAIL/FLD``): a forming
  limit curve in the principal in-plane strains (shells).

The size-regularised criteria take as element size the length of the
element time step (OpenRadioss ``ALDT``) on shells, and `V^{1/3}` on solids
(Hex8R, Tet4, Penta6; ``charlen_source='volume'``, as for the ductile damage;
until 2026-12 the solids passed no length, so a ``/FAIL/TAB1`` or
``/FAIL/BIQUAD`` size function on solids was read at zero size).
:class:`~crashproof.explicit.failure.TimeStepErosion` deletes elements whose
time step falls below a limit (``/DT/SHELL/DEL``, ``/DT/BRICK/DEL``), which
keeps a run with a few collapsing elements from stalling. Erosion by
``eps_max`` of the Johnson-Cook law is the simplest rule and the one of the
crash-tube decks.


Ductile damage of metals
------------------------

:mod:`crashproof.explicit.ductile` is the damage model of the Abaqus
Analysis User's Guide, "Damage and failure for ductile metals", for the J2
materials of :doc:`metals` (shells and solids, with or without temperature). It is a
criterion of :class:`~crashproof.explicit.failure.FailureMaterial`
(:class:`~crashproof.explicit.ductile.DuctileDamage`, built with
:func:`~crashproof.explicit.ductile.ductile_material`), so the material keeps
integrating the effective (undamaged) stress `\bar{\boldsymbol\sigma}` and
the element sees `\boldsymbol\sigma = (1 - D)\bar{\boldsymbol\sigma}`.

*Initiation.* Each mechanism accumulates `\omega = \int
d\bar\varepsilon^{pl}/\bar\varepsilon^{pl}_0` and initiates at `\omega =
1`, with

* the ductile criterion (:class:`~crashproof.explicit.ductile.DuctileInitiation`):
  `\bar\varepsilon^{pl}_D(\eta, \dot{\bar\varepsilon}^{pl})` tabulated in the
  triaxiality `\eta = \sigma_m/\bar\sigma` (Hooputra et al., 2004);
* the shear criterion (:class:`~crashproof.explicit.ductile.ShearInitiation`):
  `\bar\varepsilon^{pl}_S(\theta_s, \dot{\bar\varepsilon}^{pl})` in the shear
  stress ratio `\theta_s = (q + k_s p)/\tau_{max}`;
* the Johnson-Cook criterion
  (:class:`~crashproof.explicit.ductile.JohnsonCookInitiation`):
  `[d_1 + d_2 e^{-d_3\eta}][1 + d_4\ln(\dot{\bar\varepsilon}^{pl}/
  \dot\varepsilon_0)](1 + d_5\hat T)`, the temperature from the material.

Tables are linear in their stress measure and in the logarithm of the plastic
strain rate, and constant beyond their end points. The sign of `d_3` and the
logarithmic rate interpolation are those of Abaqus/Explicit, found by the
single-element comparisons below (Johnson and Cook write `\exp(D_3\sigma^*)`,
as :class:`~crashproof.explicit.failure.JohnsonCookFailure` for
``/FAIL/JOHNSON``).

*Evolution.* After initiation the effective plastic displacement grows as
`\dot{\bar u}^{pl} = L\dot{\bar\varepsilon}^{pl}` with the characteristic
length `L` of the element (Hillerborg et al., 1976): `V^{1/3}` of a solid,
`\sqrt{A}` of a shell, of the current configuration (as Abaqus: `L`
reproduces the deletion strain of 1, 2 mm cubes and of a 1 x 1 x 3 mm
element, and the damage rate of a stretched shell follows its current
area). The damage
`d` is linear or exponential in `\bar u^{pl}/\bar u^{pl}_f`
(``TYPE=DISPLACEMENT``), or follows from the fracture energy `G_f`
(``TYPE=ENERGY``: linear with `\bar u^{pl}_f = 2G_f/\sigma_{y0}`, exponential
`d = 1 - \exp(-\int\bar\sigma_y d\bar u^{pl}/G_f)`),
:class:`~crashproof.explicit.ductile.DamageEvolution`. Several mechanisms
combine by the maximum (default) or multiplicatively; an optional viscous
regularisation `\dot D_v = (D - D_v)/\eta_v` lags the damage (an API option:
Abaqus/Explicit, and so the Abaqus reader, ignore ``*DAMAGE STABILIZATION`` for
ductile damage).

*Deletion and energy.* `D` is bounded by `D_{max}` (``MAX DEGRADATION``); at
`D_{max}` the point fails and the element is deleted at once (solids: at the
point; shells: when all the points through the thickness have failed). The
stress work splits into the recoverable `(1 - D)Y`, the plastic dissipation
`(1 - D)\bar{\boldsymbol\sigma}:d\boldsymbol\varepsilon^p` (``ALLPD``) and the
damage dissipation `Y\,dD`, `Y = \tfrac12\bar{\boldsymbol\sigma}:\boldsymbol
C^{-1}:\bar{\boldsymbol\sigma}` (``ALLDMD``, the block attribute ``edmd``);
this is the split of Abaqus (``ALLDMD`` = `\sigma^2/2E` per unit volume for
a bar broken in tension, matched to four digits). The damage (``SDEG``) and
the temperature (``TEMP``) are element fields of the agent output
(:doc:`explicit_agent_output`) and of the VTK files when a block has them.

All the state is in flat per-point arrays (four variables per mechanism, the
damage and the damage energy), as in the other point materials. The model
runs in the torch blocks and, with one ``DuctileDamage`` per material, in the
compiled four-node shells and solids, see :doc:`compiled_blocks`.


Time-step deletion of shells
----------------------------

This deletion is off by default.
:func:`~crashproof.explicit.shell4.set_dt_delete` gives the ``Shell4`` and
``ShellQEPH`` blocks (torch and compiled) a threshold `\Delta t_{del} =
\max(\Delta t_{abs}, r \min_e \Delta t^0_e)`: a live element whose time step
on the current geometry (before the safety factor) falls below it is deleted
at the end of the increment and no longer limits the time step. It is the
distortion-based deletion of Abaqus/Explicit on the stable time increment
(``*SECTION CONTROLS, DELETE DISTORTED ELEMENT``) and the minimum shell time
step with deletion of OpenRadioss (``/DT/SHELL/DEL``, Radioss Reference
Guide). By default the ratio applies to the smallest initial time step of
the block; with ``per_element=True`` each element is compared with its own
initial time step, `\Delta t_{del,e} = \max(\Delta t_{abs}, r\,\Delta
t^0_e)`, as Abaqus does: its deletion criteria are "the ratio of the
deletion measure over the original value of the element" (Abaqus Analysis
User's Guide 2021, "Controlling distortion-based element deletion in
Abaqus/Explicit"; the first data line of ``DELETE DISTORTED ELEMENT`` is the
stable time increment ratio). ``Shell3`` (torch and compiled) and ``Shell4FI``
(torch) carry both variants, and in torch the time step on the damaged moduli
(:func:`~crashproof.explicit.shell4.set_dt_damaged`, see
:doc:`composites`). Both manuals warn that it can
remove elements that carry load; it is meant for elements that have lost
their stiffness, e.g. crushed composite shells (:doc:`composites`).


References
----------

- Johnson, G. R. and Cook, W. H. (1985). Fracture characteristics of three
  metals subjected to various strains, strain rates, temperatures and
  pressures. Engineering Fracture Mechanics, 21(1), 31-48.
  https://doi.org/10.1016/0013-7944(85)90052-9
- Hooputra, H., Gese, H., Dell, H. and Werner, H. (2004). A comprehensive
  failure model for crashworthiness simulation of aluminium extrusions.
  International Journal of Crashworthiness, 9(5), 449-464.
  https://doi.org/10.1533/ijcr.2004.0289
- Hillerborg, A., Modeer, M. and Petersson, P.-E. (1976). Analysis of crack
  formation and crack growth in concrete by means of fracture mechanics and
  finite elements. Cement and Concrete Research, 6(6), 773-781.
  https://doi.org/10.1016/0008-8846(76)90007-7
