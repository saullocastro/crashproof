Materials of the general solver
===============================

The element blocks call a *point material* at each integration point. Two
interfaces exist, both on batches of points as torch tensors:

* the plane-stress interface of the shell points
  (:mod:`crashproof.explicit.plane_stress`): in-plane strain increments
  (11, 22, 12) in the corotational frame of the point, the stress at the
  start of the increment and the state variables; it returns the new stress,
  the state variables, the dissipated energy density and the thickness
  strain increment that keeps `\sigma_{33} = 0`;
* the three-dimensional interface of the solid points
  (:mod:`crashproof.explicit.solid_materials`): six strain increments with
  engineering shear in the element frame.

Both carry the density, the modulus of the wave speed used for the time
step and a deletion flag per point. The transverse shear of the shells is
elastic and handled by the elements. Any object with this interface can be
given to a block, which is how the failure criteria, the layered sections
and the anisotropic laws below plug in without changes of the elements.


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
shell and the solid versions. The temperature term is not reproduced.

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
element time step (OpenRadioss ``ALDT``) when the material asks for it.
:class:`~crashproof.explicit.failure.TimeStepErosion` deletes elements whose
time step falls below a limit (``/DT/SHELL/DEL``, ``/DT/BRICK/DEL``), which
keeps a run with a few collapsing elements from stalling. Erosion by
``eps_max`` of the Johnson-Cook law is the simplest rule and the one of the
crash-tube decks.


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
components an isotropic law is the usual choice.


Layered composite shells
------------------------

:class:`~crashproof.explicit.composite.LayeredSection` maps plies (thickness,
angle, material, points per ply) onto the points through the thickness of
any shell block, rotates strain increments and stresses between the element
frame and each ply frame, gives the transverse shear stiffness of the
section and decides the deletion of the element. It is built from
``/PROP/SH_COMP`` or ``/PROP/SH_SANDW`` and is passed to the shell as its
material. The ply materials are

* :class:`~crashproof.explicit.composite.OrthotropicPlaneStress`, linear
  orthotropic;
* :class:`~crashproof.explicit.composite.TsaiWuCompSh`, orthotropic with
  Tsai-Wu plasticity, tensile damage and failure (``/MAT/COMPSH``,
  ``LAW25``);
* :class:`~crashproof.explicit.composite.CCF3DPlaneStress`, the fibre-layer
  damage model ``ccf3d`` of the coupon solver (:doc:`materials`) with
  `\sigma_{33} = 0` solved exactly, for shells of 3D-printed
  continuous-fibre walls.

The section reproduces classical lamination theory to round-off on
distorted meshes. Delamination is modelled with cohesive elements between
shell layers (:doc:`explicit_elements`).

The compiled shell blocks (:mod:`~crashproof.explicit.fused_shell`,
``csrc/fex_shell.h``, one thread per element on the CPU or the GPU) take
layered sections of
:class:`~crashproof.explicit.composite.OrthotropicPlaneStress` and
:class:`~crashproof.explicit.composite.TsaiWuCompSh` plies (up to 32 points
through the thickness and four ply materials per section), with the
rotations into the ply axes, the transverse shear stiffness ``Gts``, the
Tsai-Wu return, tensile damage, the stress decay of failed points and the
deletion rules of the section (``Ioff``, ``P_thick_fail``).
:func:`~crashproof.explicit.fused_shell.fuse_model` switches such blocks to
the compiled ones; the results equal those of the torch blocks to round-off
(``verif/crash/fused/check_composite.py``). Sections with
:class:`~crashproof.explicit.composite.CCF3DPlaneStress` plies stay in torch.


Foams and honeycombs
--------------------

For the cores of filled and sandwich absorbers, with the solid interface:

* :class:`~crashproof.explicit.foam.TabulatedFoam` (``/MAT/LAW70``): nonlinear
  elastic foam following tabulated stress-strain curves for several strain
  rates, with unloading by curves or by a hysteresis factor and the rate
  filter of the law;
* :class:`~crashproof.explicit.foam.Honeycomb` (``/MAT/LAW28``): orthotropic,
  uncoupled directions with tabulated limit stresses and failure by tension
  or shear strain, in material axes fixed in the element frame
  (:class:`~crashproof.explicit.foam.Hex8RAxes`,
  :func:`~crashproof.explicit.foam.material_axes`).


References
----------

- Johnson, G. R. and Cook, W. H. (1985). Fracture characteristics of three
  metals subjected to various strains, strain rates, temperatures and
  pressures. Engineering Fracture Mechanics, 21(1), 31-48.
  https://doi.org/10.1016/0013-7944(85)90052-9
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
- Tsai, S. W. and Wu, E. M. (1971). A general theory of strength for
  anisotropic materials. Journal of Composite Materials, 5(1), 58-80.
  https://doi.org/10.1177/002199837100500106
