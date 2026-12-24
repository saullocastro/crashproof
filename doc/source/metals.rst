Metal plasticity
================

Johnson-Cook plasticity
-----------------------

:class:`~crashproof.explicit.plane_stress.J2JohnsonCookPlaneStress` and
:class:`~crashproof.explicit.solid_materials.J2JohnsonCookSolid` are von Mises
plasticity with the isotropic hardening of Johnson and Cook,
`\sigma_y = (a + b\,\bar\varepsilon_p^{\,n})(1 + c \ln(\dot\varepsilon /
\dot\varepsilon_0))`, capped by ``sig_max``, the OpenRadioss
``/MAT/PLAS_JOHNS`` with both input forms (``Iflag 1`` converts the
ultimate tensile stress and strain, :func:`~crashproof.explicit.plane_stress.jc_from_uts`),
the strain-rate term with the plastic, total or deviatoric strain rate
(``vp``) and the rate filter, and erosion at the plastic strain ``eps_max``. The hardening law is
:class:`~crashproof.explicit.plane_stress.JohnsonCookHardening`, shared by the
shell and the solid versions. The solid's default pressure is that of
OpenRadioss law 2, `p = K(\rho/\rho_0 - 1)`, evaluated as
`K\,\mathrm{expm1}(-\varepsilon_v)` with the accumulated volumetric strain
`\varepsilon_v` (no cancellation at small `\varepsilon_v`).

The temperature term `1 - \hat T^m`, `\hat T = (T - T_{ref})/(T_{melt} -
T_{ref})` bounded to `[0, 1]`, multiplies the flow stress when the hardening
has ``m > 0`` and the material a temperature
(:class:`~crashproof.explicit.plane_stress.AdiabaticHeating`, one more state
variable per point, ``temperature_index``). Adiabatic heating raises it by
`\Delta T = \eta\,\Delta w_p/(\rho c_p)` with the plastic work density of
the increment and the Taylor-Quinney coefficient `\eta` (0.9 by default,
Abaqus ``*INELASTIC HEAT FRACTION``); the flow stress uses the temperature of
the start of the increment. Without heating (no `c_p`) the temperature stays
at its initial value (an isothermal analysis at that temperature). Abaqus:
``*PLASTIC, HARDENING=JOHNSON COOK`` (``m``, melting and transition
temperatures), ``*SPECIFIC HEAT``, ``*INELASTIC HEAT FRACTION``,
``*DYNAMIC, EXPLICIT, ADIABATIC``, ``*INITIAL CONDITIONS,
TYPE=TEMPERATURE``. OpenRadioss ``/MAT/PLAS_JOHNS``: ``m``, ``T_melt``,
``T_r`` (default 300 K) and ``rhoC_p``; the temperature starts at ``T_r`` and
grows with the plastic work with `\eta = 1` (the reference guide derives it
from the internal energy, whose elastic part this neglects; not compared with
OpenRadioss), ``T_max`` is not used. Without ``m`` the materials and their
state variables are those of the isothermal law.

In plane stress the return mapping is chosen with ``iplas``:

* ``iplas = 1``: the plane-stress return mapping of Simo and Taylor (1986),
  iterated to convergence (default), or, with ``return_map='radioss'``, the
  OpenRadioss ``Iplas 1`` form with two Newton updates and the initial
  slope, for one-to-one comparisons;
* ``iplas = 0``: radial scaling of the trial stress (OpenRadioss ``Iplas`` 0
  and 2), cheaper and less accurate in strongly non-proportional paths.

The default strain-rate filter of OpenRadioss is a cut-off frequency of
10 kHz; in deck units it is `10^4` times the time unit (a cut-off of 10 per
ms in a deck in ms).

.. _rate-hardening-round-off:

**Rate hardening and round-off.** The rate factor is evaluated explicitly from
the strain rate of the increment, so the logarithmic term acts as a viscosity
`\eta = \mathrm{d}\sigma_y / \mathrm{d}\dot\varepsilon = C \sigma_0 /
\dot\varepsilon` (`\sigma_0` the flow stress without the rate factor), without
bound as the rate falls towards `\dot\varepsilon_0`. A viscous stress taken at the half step
is stable in central differences only for `s^2 + 2 s\, \alpha\eta / (E \Delta
t_c) < 1`, with `s = \Delta t / \Delta t_c` and `\alpha` the factor of the
strain-rate filter (a linear estimate with the elastic stiffness; 1 without filter). At low
rates this is violated and the smallest perturbation grows until the rates it
causes are high enough: a rate noise of small amplitude, not a bifurcation of the structure. In a
pulled strip with a hole (`C = 0.01`, about 370/s) a perturbation of 1e-15
grows to 4e-6 to 8e-6 of the displacements in 120 increments, and to 9e-8 and 2e-12 in the same
time with a half and a quarter of the increment; without the rate term, with
`\dot\varepsilon_0` above the rates, for `C \le 0.003` or with a filter
(``fcut`` of 200 kHz or lower) it stays at 1e-15. The energies change by less than
2e-4 and the mean force by 5e-4 against a quarter of the increment, the plastic strains by 0.3 %
(rms, against an eighth). The filter has its own error, the lag `1 / (2 \pi f_{cut})` of the
rate: 0.4 % in the plastic strains at 400 kHz (nearly stable), 0.6 % at 200 kHz and 1.8 % at 50 kHz in this
event of 0.0185 ms. Set ``fcut`` where runs are to be compared to round-off, as high as the
criterion allows and with a lag well below the duration of the event
(``verif/crash/rate_stability/perturbed_strip.py``). Tabulated curves interpolated linearly in
the rate have a bounded viscosity and did not show the growth.


Tabulated plasticity
--------------------

:mod:`crashproof.explicit.tabulated` holds the OpenRadioss ``/MAT/PLAS_TAB``
(``LAW36``), the common sheet-metal law of automotive decks: one yield curve
per strain rate, interpolated in the filtered strain rate, with scale
factors, the tension-strain damage of the law and the wave speed of
OpenRadioss for the time step
(:class:`~crashproof.explicit.tabulated.TabulatedJ2PlaneStress`,
:class:`~crashproof.explicit.tabulated.TabulatedJ2Solid`). Tables are
extrapolated linearly beyond their end points, the convention of the
OpenRadioss functions.


Anisotropic sheet plasticity
----------------------------

:class:`~crashproof.explicit.anisotropic.AnisotropicPlaneStress` is plane-stress
plasticity of rolled sheets with an orthotropic yield function in the axes
of the sheet, associated flow and isotropic hardening, with exact return
mappings:

* Hill (1948) from the Lankford coefficients, with Swift hardening
  (``/MAT/HILL``, ``LAW32``) or tabulated curves (``/MAT/HILL_TAB``,
  ``LAW43``);
* Barlat and Lian (1989) with the exponent `m` (``/MAT/BARLAT3``,
  ``LAW57``);
* Yld2000-2d of Barlat et al. (2003) (``/MAT/BARLAT2000``, ``LAW87``), with
  the eight coefficients given or fitted to yield stresses and r-values
  (:func:`~crashproof.explicit.anisotropic.fit_yld2000`, which reproduces the
  OpenRadioss starter fit).

The anisotropy axes are fixed in the element frame once, at the set-up of
the block, as the ply axes of the layered sections. Use these laws for
formed parts whose r-values differ markedly from 1; for most crash
components an isotropic law is the usual choice. These laws are compiled on
``Shell4``, ``ShellQEPH`` and ``Shell3`` (:doc:`compiled_blocks`).


References
----------

- Johnson, G. R. and Cook, W. H. (1985). Fracture characteristics of three
  metals subjected to various strains, strain rates, temperatures and
  pressures. Engineering Fracture Mechanics, 21(1), 31-48.
  https://doi.org/10.1016/0013-7944(85)90052-9
- Taylor, G. I. and Quinney, H. (1934). The latent energy remaining in a
  metal after cold working. Proceedings of the Royal Society A, 143(849),
  307-326. https://doi.org/10.1098/rspa.1934.0004
- Simo, J. C. and Taylor, R. L. (1986). A return mapping algorithm for plane
  stress elastoplasticity. International Journal for Numerical Methods in
  Engineering, 22(3), 649-670. https://doi.org/10.1002/nme.1620220310
- Hill, R. (1948). A theory of the yielding and plastic flow of anisotropic
  metals. Proceedings of the Royal Society of London. Series A, 193(1033),
  281-297. https://doi.org/10.1098/rspa.1948.0045
- Barlat, F. and Lian, K. (1989). Plastic behavior and stretchability of
  sheet metals. Part I: A yield function for orthotropic sheets under plane
  stress conditions. International Journal of Plasticity, 5(1), 51-66.
  https://doi.org/10.1016/0749-6419(89)90019-3
- Barlat, F., Brem, J. C., Yoon, J. W., Chung, K., Dick, R. E., Lege, D. J.,
  Pourboghrat, F., Choi, S.-H. and Chu, E. (2003). Plane stress yield
  function for aluminum alloy sheets - part 1: theory. International
  Journal of Plasticity, 19(9), 1297-1319.
  https://doi.org/10.1016/S0749-6419(02)00019-0
