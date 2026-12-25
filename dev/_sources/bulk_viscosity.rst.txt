Bulk viscosity
==============

Central differences have no numerical damping. Without it, the
high-frequency ringing excited by the loading, by the snap of damaged points
and by the deletion of elements would remain in the solution. As in the
Abaqus/Explicit decks of the coupons (``*Bulk Viscosity``, parameters
`b_1 = 0.06` and `b_2 = 1.2`), the solver adds to each element a pressure
proportional to its volumetric strain rate, linear and quadratic, the
artificial viscosity introduced by von Neumann and Richtmyer (1950) for
shocks.

With the volumetric strain increment of the element, `\Delta
\bar{\varepsilon}_{vol}` of :eq:`c3-md`, its rate `\dot{\varepsilon}_{vol}
= \Delta \bar{\varepsilon}_{vol} / \Delta t` (``edot``), the scaled density
`\rho^s`, the dilatational wave speed `c_d` and the current
Flanagan-Belytschko length `L_e` of :eq:`c3-Lfb`, the bulk viscosity stress
is

.. math::
    :label: bv-p

    p^{bv} = b_1 \, \rho^s c_d \, L_e \, \dot{\varepsilon}_{vol}
    - \rho^s \left( b_2 L_e \dot{\varepsilon}_{vol} \right)^2
      \left[ \dot{\varepsilon}_{vol} < 0 \right],

a mean stress added to the diagonal of the Cauchy stress of every point of
the element, :eq:`kf-sig`. The linear term damps the oscillations of the
highest frequency of the element; it is a fraction `b_1` of the critical
damping of that mode, which lowers the stable increment by the factor
`\sqrt{1 + b_1^2} - b_1` of :eq:`ei-dt`. The quadratic term acts only in
compression and prevents an element from collapsing under a high rate of
volume decrease. Both terms vanish in deleted elements.

The wave speed of the linear term is `c_d = \sqrt{M / \rho^s}` with the
modulus ``wave_modulus`` of the material: `\lambda + 2 \mu` for the
isotropic materials and, for ``ccf3d``, the modulus that Abaqus derives for
the user material (``ms_modulus``, see :doc:`explicit_integration`), so that
the damping is that of the reference model. The length `L_e` is evaluated on
the current configuration at every increment.

The work of the bulk viscosity stress is not part of the internal energy:
it is accumulated in ``ALLVD``, see :doc:`energies`. The parameters are read
from the deck into ``Model.bulk`` (default ``(0.06, 1.2)``).


References
----------

* von Neumann, J., and Richtmyer, R. D. (1950). A method for the numerical
  calculation of hydrodynamic shocks. *Journal of Applied Physics*, 21(3),
  232-237. https://doi.org/10.1063/1.1699639
