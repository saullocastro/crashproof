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
``T_r`` (default 298 K) and ``rhoC_p``; the temperature starts at ``T_r`` and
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
materials above (shells and solids, with or without temperature). It is a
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
damage and the damage energy), as the other point materials, so the update
can move into the compiled kernels later; for now these materials run in the
torch blocks.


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
  continuous-fibre walls; it has no plastic strain, so its dissipated energy
  is damage (``ALLDMD``, as ``PlyDamage``).

The energy a layered section dissipates goes to ``ALLDMD`` when all its
dissipating plies are damage models (``PlyDamage``, ``CCF3DPlaneStress``;
elastic ``OrthotropicPlaneStress`` plies do not count) and to ``ALLPD``
otherwise (a section with a Tsai-Wu ply).

The section reproduces classical lamination theory to round-off on
distorted meshes. Delamination is modelled with cohesive elements between
shell layers (:doc:`explicit_elements`).

The compiled shell blocks (:mod:`~crashproof.explicit.fused_shell`,
``csrc/fex_shell.h``, one thread per element on the CPU or the GPU) take
layered sections of
:class:`~crashproof.explicit.composite.OrthotropicPlaneStress`,
:class:`~crashproof.explicit.composite.TsaiWuCompSh`,
:class:`~crashproof.explicit.ply_damage.PlyDamage` and
:class:`~crashproof.explicit.composite.CCF3DPlaneStress` plies (up to 32 points
through the thickness and four ply materials per section), with the
rotations into the ply axes, the transverse shear stiffness ``Gts``, the
Tsai-Wu return, tensile damage, the stress decay of failed points, the
progressive damage of PlyDamage (Hashin, or Puck in closed form; viscous
regularisation, ``dmax``, the dissipated energy ``ALLDMD``), the ccf3d
update of CCF3DPlaneStress (the thickness strain of `\sigma_{33} = 0`, the
three-dimensional core of ``csrc/ccf3d.cuh`` shared with the coupon solver:
fibre tension and kinking, the matrix bound and fracture-plane search, crack
band, viscosity, the deletion flag) and the deletion rules of the section
(``Ioff``, ``P_thick_fail``; progressive or immediate removal).
:func:`~crashproof.explicit.fused_shell.fuse_model` switches such blocks to
the compiled ones; the results equal those of the torch blocks to round-off
(``verif/crash/fused/check_composite.py``, ``check_plydamage.py``,
``check_ccf3d.py``; for ccf3d plies two state variables that plane stress
leaves to the sign of a round-off quantity, `d_3` and the fracture-plane
angle, may differ without effect on the stress). The ply materials of a
block are kept in a buffer in device memory (about 27 kB, read through a
pointer), so the kernel arguments stay at 1.5 kB of the 4 kB limit. Puck
plies with ``method='search'`` and subclasses of the ply materials stay in
torch; :func:`~crashproof.explicit.fused_shell.why_not` and the ``report``
of ``fuse_model`` give the reason.

Shells with forming-limit failure also compile: a
:class:`~crashproof.explicit.failure.FailureMaterial` around
:class:`~crashproof.explicit.plane_stress.J2JohnsonCookPlaneStress` with one
to four :class:`~crashproof.explicit.failure.FLDFailure` criteria (any curve,
``Ifail_sh`` 1, 2, 3, ``Istrain`` 0 and 1, ``P_thick_fail`` by weight or
count, progressive removal) runs in a separate instance of the shell kernel
with the total strain, the principal strains and the curve of each
criterion evaluated as in torch (``verif/crash/fused/check_cases.py
--variants``, the ``+fld`` cases: plates of QEPH and Belytschko-Tsay shells
torn by the forming limit, equal to torch to round-off with the same
elements deleted at the same increments).

All other failure models of J2 shells run in a second, general instance of
the kernel (``csrc/fex_shell_fm.h``):

* the points: :class:`~crashproof.explicit.plane_stress.J2JohnsonCookPlaneStress`
  with or without adiabatic heating (``thermal``), and
  :class:`~crashproof.explicit.tabulated.TabulatedJ2PlaneStress` (up to 16
  rate curves, both returns, ``iplas`` 0 and 1, tension failure strains),
  each alone or in a FailureMaterial;
* one to six criteria in any order: Johnson-Cook (with ``d5``), tabulated
  (``/FAIL/TAB1`` with element-size factor and fading), biquad,
  Cockcroft-Latham, FLD, and one
  :class:`~crashproof.explicit.ductile.DuctileDamage` (one to three
  mechanisms, evolution, viscosity, ``dmax``, ``delete``), with the split of the
  dissipated energy into ``ALLPD`` and ``ALLDMD`` and the heating by its plastic part;
* the element length of the criterion (time step or `\sqrt{A}`, first or current
  increment), the ``P_thickfail`` rules by weight and by count, progressive or
  immediate removal.

The criteria are the functions of the compiled solids (``csrc/fex_solid.h``),
which take the plane stress as the three-dimensional stress `(\sigma_{11},
\sigma_{22}, 0, \sigma_{12}, 0, 0)`; the triaxiality, the Cockcroft-Latham
criterion (largest in-plane principal stress) and the elastic energy have
their plane-stress form. The settings are in the device buffer of the block,
so the kernel arguments do not grow. Checked against torch by
``verif/crash/fused/check_shell_fail.py`` and ``tests/test_fused_shell_fail.py``.
A FailureMaterial on layered sections, two DuctileDamage criteria and more than six criteria
stay in torch with the reason, and so does the block ``Shell4FI`` with any material.

Anisotropic sheet plasticity
(:class:`~crashproof.explicit.anisotropic.AnisotropicPlaneStress`, see `Anisotropic sheet plasticity`_: Hill,
Barlat 1989 and Yld2000-2d, every hardening, strain-rate definition, return map
and the plastic-strain dependent modulus), alone or in a FailureMaterial, runs in an instance of
its own (``csrc/fex_shell_an.h``). The return equations are those of the torch class; the
derivatives of the yield functions are in closed form and the iterations end at the same relative
tolerance (`10^{-12}`).

The three-node block :class:`~crashproof.explicit.shell3.Shell3` compiles with all the materials
above (``csrc/fex_shell_tri.h``: its own kinematics, the same integration through the thickness),
so a mesh of quadrilaterals and triangles is compiled as a whole. Only its time step on the
damaged moduli (``set_dt_delete(damaged=True)``) stays in torch. Both are checked against torch by
``verif/crash/fused/check_shell3_aniso.py`` and ``tests/test_fused_shell3.py``.
:ref:`performance-compiled-inventory` lists what is compiled.


Ply failure criteria and progressive damage
-------------------------------------------

:class:`~crashproof.explicit.ply_damage.PlyDamage` is a ply material of the
layered sections with one progressive-damage model and interchangeable
initiation criteria. It is the model of Abaqus for fibre-reinforced
composites (Lapczyk and Hurtado, 2007; Matzenmiller, Lubliner and Taylor,
1995):

* four damage modes, fibre tension and compression, matrix tension and
  compression, with damage variables `d_{ft}, d_{fc}, d_{mt}, d_{mc}`; the
  stiffness uses `d_f` and `d_m` of the active sign of the effective
  stress and `d_s = 1 - \prod_I (1 - d_I)`;
* initiation when the stress exposure `f_I` of a mode reaches 1, with the
  effective stress `\hat{\boldsymbol\sigma} = \boldsymbol{M}\boldsymbol\sigma`;
* linear softening on an equivalent displacement per mode,
  `\delta = L_c\sqrt{\ldots}` with the characteristic length `L_c =
  \sqrt{A}` of the shell (crack band): the energy per unit crack area is the
  fracture energy `G_I` of the mode whatever the element size, as long as
  `\delta^f_I > \delta^0_I` (`L_c < 2 G_I E / S^2` in uniaxial loading,
  else the point fails at once, brittle);
* irreversible damage, secant unloading to the origin, viscous
  regularisation `\dot d^v_I = (d_I - d^v_I)/\eta_I` (backward Euler);
* failure of a point when the fibre damage reaches ``dmax`` (1; compared as
  `d^v \ge (1 - 10^{-12}) d_{max}`, off the last bit), deletion of
  the element when all its points through the thickness have failed
  (``LayeredSection`` default rule), at once as in Abaqus/Explicit
  (``erosion = 'immediate'``; the shells otherwise use the progressive
  removal of OpenRadioss); points with full matrix damage only stay;
* optional (``failure = 'fibre+matrix'``, off by default): a point also
  fails when a matrix damage variable reaches ``dmax``, see *Crushed
  composite shells and the time step* below;
* the dissipated energy is the material dissipation ``edis`` of the shells
  and the solver energy ``ALLDMD`` (the sum of ``edis`` over the blocks; it is
  part of ``ALLIE``, so the balance ``ALLWK = ALLIE + ALLKE`` is unchanged).

**Crushed composite shells and the time step.** With the defaults
(``dmax = 1``, point failure on the fibre modes only) a live shell can lose
all in-plane stiffness in one direction: in the [0/45/-45/90]s composite
crash tube (``verif/crash/plydt``) a circumferential row of shells has its 0
and ±45 plies failed in fibre compression while the 90 plies (hoop fibres,
not loaded) only reach `d_{mc} = 1`. The element is not deleted (2 of 8
points stay), its laminate stiffness has a zero eigenvalue, and the row is
flattened axially to 1 % of its length (area 0.8 %). The time step of the
shells uses the undamaged wave speed and the current geometry, so it falls
by a factor 100 (1.2e-4 to 1e-6 ms) until the row is pushed apart again.
Abaqus/Explicit does not show this: its element time estimate uses the
current dilatational wave speed from the effective moduli of the constitutive
response, integrated through the shell section (Abaqus Analysis User's Guide,
"Explicit dynamic analysis", Dilatational wave speed), so an element without
stiffness does not limit the increment. Three options, all off by default,
avoid it in crashproof:

* ``dmax < 1`` (e.g. 0.99, Abaqus ``*SECTION CONTROLS, MAX DEGRADATION``):
  the residual stiffness keeps the row from being flattened; points fail at
  ``dmax``;
* ``failure = 'fibre+matrix'`` on the plies: the matrix-failed hoop plies
  fail, the element is deleted by the section rule;
* time-step deletion of the shells
  (:func:`~crashproof.explicit.shell4.set_dt_delete`, see
  :doc:`explicit_elements`): elements whose time step falls below a fraction
  of the initial one are deleted (Abaqus ``DELETE DISTORTED ELEMENT``,
  OpenRadioss ``/DT/SHELL/DEL``).

A fourth option, the element time step on the damaged moduli
(:func:`~crashproof.explicit.shell4.set_dt_damaged`, off by default; torch and
compiled ``Shell4``/``ShellQEPH``, torch ``Shell3``/``Shell4FI``), follows the
Abaqus wave speed: the default time step is divided by the square root of
`r = \lambda_{max}(\boldsymbol{G}\boldsymbol{C})/\lambda_{max}(\boldsymbol{G}
\boldsymbol{C}_0)`, the ratio of the largest membrane eigenvalue of the
element with the current secant (damaged) section stiffness
`\boldsymbol{C}` to the undamaged one, bounded below by the transverse shear
mode (not damaged by PlyDamage) and by a floor `r_{min}` (0.01; 0.5 for
``ShellQEPH``, whose physical stabilisation keeps the undamaged modulus);
formula and checks in the Notes of :class:`~crashproof.explicit.shell4.Shell4`.
A single crushed element stays stable through the full softening (no energy
growth over 3,000 increments, ``tests/test_dt_damaged.py``), and the option
stays below the exact stable increment of the element alone
(``verif/crash/plydt/dt_damaged_eigen.py``). Because of the ``ShellQEPH``
floor it can enlarge the time step of the tube's crushed rows by at most
`\sqrt 2`, so on its own it does not avoid the collapse there.

On the tube (A100 MIG, ``verif/crash/plydt/fig/tube_fd_dtdam.png``) the option
alone collapses at 0.29 ms as the default and ended once in an hourglass
blow-up (1.9 ms), once at 2 ms without one. With the time-step deletion
(``ratio = 0.1``) it runs to 2 ms with 56,000 increments instead of
76,000-79,000 (6.7 against 5.6-5.8 ms per increment, 16 % less wall time),
smallest increment 1.17e-5 ms as with the deletion alone, energy error
1e-5, 404 deleted shells, 234 J absorbed (Abaqus 221 J, 373 deleted), mean
force 9.9 kN (Abaqus 9.3 kN). The per-element deletion ratio gave 240,
242 and 204 J (379, 382, 555 deleted), but one run of four blew up through
the hourglass energy at 0.99 ms and one ended with 30 % hourglass energy;
the block ratio gave 242-248 J (346-384 deleted) in three runs. The compiled
GPU runs were not bit-reproducible (the nodal masses are summed with
atomics), so repeated runs differ by about 10 % in the absorbed energy and
the deleted shells (five runs: 230-258 J, 315-449 deleted), and the
blow-ups did not recur when rerun. With
:func:`~crashproof.explicit.determinism.set_deterministic` two runs are
bitwise equal; then the per-element ratio ran to 2 ms (198 J, 402 deleted,
hourglass 12 %) and the damaged-modulus time step alone collapsed again
(2e-8 ms at 1.12 ms): that collapse is a property of the option, the
per-element blow-up was one trajectory among many.

On the tube to its end time (2 ms) all three run without a collapse; the
time-step deletion with ``ratio = 0.1`` is closest to Abaqus/Explicit
(absorbed energy 226 J against 221 J, 440 against 373 deleted shells),
``dmax = 0.99`` absorbs 19 % more (106 deleted) and ``'fibre+matrix'`` half
(931 deleted).

The deletion rule of Abaqus/Explicit for shells (deleted when at most one
section point is active, ``SHELL DELETION NUMBER = 1``; ``p_thick_fail =
-0.875`` for 8 plies) does not help here (6 of 8 points failed).

The initiation criteria are

* :class:`~crashproof.explicit.ply_damage.HashinCriterion`: Hashin (1980,
  ``alpha = 1``) or Hashin-Rotem (1973, ``alpha = 0``, the Abaqus default) as
  in ``*DAMAGE INITIATION, CRITERION=HASHIN``;
* :class:`~crashproof.explicit.ply_damage.PuckCriterion`: Puck's fibre
  failure and inter-fibre failure on the action plane (Puck and Schuermann,
  1998, 2002; VDI 2014), modes A, B and C, with the recommended inclination
  parameters (carbon 0.35/0.30, glass 0.30/0.25) and the coupled
  `p_{\perp\perp}^{(-)}`. The plane-stress closed form is used by default;
  ``method='search'`` maximises the action-plane exposure over the fracture
  angle (1-degree grid and 40 golden-section steps: the exposure to
  round-off, the angle to about `2\cdot 10^{-5}` degrees, limited by the
  flatness of the exposure at its maximum) and is needed for an independent
  `p_{\perp\perp}^{(-)}`. Mode A drives the matrix tension damage, modes B
  and C the matrix compression damage; the fracture angle and the mode at
  initiation are stored.

The model runs as vectorised torch on CPU or GPU and in the compiled shell
blocks (Hashin and the closed form of Puck; above), which give the same
results to round-off and keep the same state variables. Not included: the
weakening of inter-fibre failure by `\sigma_1` (`\eta_{w1}`), Puck's fibre
failure with fibre properties and damage of the transverse shear stiffness.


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


Hyperelastic and viscoelastic solids
------------------------------------

:mod:`crashproof.explicit.hyperelastic` has the isotropic hyperelastic forms
of the Abaqus ``*HYPERELASTIC`` keyword, for elastomer pads and polymer
absorbers on Hex8R, Tet4, Tet10M and Penta6:
:class:`~crashproof.explicit.hyperelastic.PolynomialHyperelastic` (polynomial
`N \le 2`, with :func:`~crashproof.explicit.hyperelastic.neo_hooke`,
:func:`~crashproof.explicit.hyperelastic.mooney_rivlin`,
:func:`~crashproof.explicit.hyperelastic.reduced_polynomial` and
:func:`~crashproof.explicit.hyperelastic.yeoh`),
:class:`~crashproof.explicit.hyperelastic.OgdenHyperelastic` and
:class:`~crashproof.explicit.hyperelastic.ArrudaBoyceHyperelastic`, all with
the compressible volumetric term `\sum_i (J - 1)^{2i}/D_i` (Arruda-Boyce:
`((J^2 - 1)/2 - \ln J)/D`). `D_1 = 0` (incompressible in Abaqus/Standard)
gives the Abaqus/Explicit default `K_0 = 20\mu_0`.

These materials are total, not incremental: they declare ``uses_F`` and the
element passes the deformation gradient at the end of the increment in the
frame of its stress update (Hex8R its mean gradient `\sum_I \boldsymbol x_I
\otimes \boldsymbol b^0_I / V_0`; the tetrahedra and Penta6 the gradient of
each point, the `\bar{\boldsymbol F}` of de Souza Neto et al. (1996) with the
mean dilatation). The Cauchy stress is `\boldsymbol\tau/J` with the Kirchhoff
stress of the strain energy, so the response is path-independent and
objective with both stress updates; the stress work equals the strain energy
(ALLIE = ALLSE). The compiled solid blocks take them
(:ref:`explicit-compiled-solids`).

*Time step.* ``wave_modulus`` is `K_0 + \tfrac43\mu_0` with the initial
moduli; each point also keeps the bulk tangent of the volumetric term,
`K_t(J) = J\,dp/dJ` in closed form (``bulk_tangent``: polynomial `J\sum_i
2i(2i-1)(J-1)^{2i-2}/D_i`, Ogden ``'log'`` `K/J`, Arruda-Boyce `(J + 1/J)/D`),
and the effective shear modulus of its increment, `2\hat\mu =
\Delta\boldsymbol s:\Delta\boldsymbol e/\Delta\boldsymbol e:\Delta
\boldsymbol e` (as Abaqus/Explicit estimates the wave speed of nonlinear
materials), and the element time step on the current geometry uses
`\max(K_0 + \tfrac43\mu_0, K_t + \tfrac43\hat\mu)`, so stiffening in large
stretch shortens the step and softening never lengthens it beyond the
initial value. The bulk part used to be the secant of the increment, `\hat K
= \Delta\sigma_m/\Delta\varepsilon_v`; for nearly incompressible rubber
`\Delta\varepsilon_v` is tiny and differs from the change of `\ln J` at
second order, so `\hat K` jumped to several `K_0` from one increment to the
next (up to 4.3 `K_0` in a ``Tet10M`` block) and the time step followed
round-off; `K_t(J)` is smooth. With Prony terms the tangent is that of the
instantaneous spring, an upper bound of the viscous branches. *Hourglass control.* The physical stabilisation of Hex8R uses
the initial shear modulus `\mu_0` and the Poisson ratio of `K_0, \mu_0`: in
the elastomer the hourglass modes are small strains about the current state,
and a constant `\mu_0` keeps the stabilisation elastic (no energy is lost in
it); the plastic scaling ``hg_plastic`` sees no dissipation and keeps
`\mu_0`.

*Viscoelasticity.*
:class:`~crashproof.explicit.hyperelastic.Viscoelastic` adds a Prony series
in shear and bulk (Abaqus ``*VISCOELASTIC, TIME=PRONY``: `g_i, k_i, \tau_i`)
to a hyperelastic material at finite strain (the form of Simo (1987): the
deviatoric instantaneous Kirchhoff stress pulled back with `\bar{\boldsymbol
F} = J^{-1/3}\boldsymbol F` to an isochoric second Piola-Kirchhoff stress,
hereditary integrals there, updated exactly for a linear history in the
increment, pushed forward and made deviatoric; identified as the form of
Abaqus/Explicit by comparison, a mixed transport differs from it by 19 % in
cyclic loading),
or to :class:`~crashproof.explicit.hex8r.ElasticSolid` (small-strain Prony
model on the hypoelastic instantaneous stress, its tensor state variables
rotated with the stress by the Jaumann update). The moduli of the base
material are instantaneous or long-term (``moduli``; the Abaqus default is
``LONG TERM`` for both ``*HYPERELASTIC`` and ``*ELASTIC``, checked against
Abaqus/Explicit 2023: a deck without ``MODULI`` differs by 10 % from
``MODULI=INSTANTANEOUS`` and agrees with the long-term reading).
The dissipated energy goes to ``ALLCD``, the energy that Abaqus reports as
creep dissipation for viscoelastic materials (checked: the linear relaxation
case agrees to 2e-4), and to the agent output; with the default
``dissipation_form = 'balance'`` it is the stress work minus the stored
energy of the long-term spring and the Maxwell branches, so ALLIE - ALLCD is
the stored energy at any strain (``'rate'``, the branch dissipation rate
`g_i\|\boldsymbol\tau^D_0 - \hat{\boldsymbol\zeta}_i\|^2/(2\mu_0\tau_i)`,
is the same in small strain and overestimates it at large strain).

*Mullins effect.* :class:`~crashproof.explicit.hyperelastic.Mullins` is the
pseudo-elastic softening of Ogden and Roxburgh (1999) in the form of the
Abaqus ``*MULLINS EFFECT`` (``r, m, beta``): `U = \eta\tilde U + \phi(\eta)
+ U^{vol}`, `\eta = 1 - \operatorname{erf}((U_m - \tilde U)/(m + \beta
U_m))/r` with the largest deviatoric energy `U_m` of the history, the damage
function `\phi` in closed form; the energy `\phi` is reported in
``ALLDMD``, as Abaqus does (checked to 3e-4). With `m = 0` the argument
of ``erf`` is `0/0` while the point has never been loaded (`U_m = 0`); it is
taken as 0 (`\eta = 1`) in torch and in the compiled kernel (before, the
stress was NaN at `F = I`).

*Readers.* ``*HYPERELASTIC`` with ``NEO HOOKE``, ``MOONEY-RIVLIN``,
``POLYNOMIAL`` (``N`` 1, 2), ``REDUCED POLYNOMIAL``, ``YEOH``, ``OGDEN`` and
``ARRUDA-BOYCE`` and the coefficients on the data lines (``TEST DATA INPUT``
and the test-data keywords are errors: no fitting), ``MODULI``;
``*MULLINS EFFECT`` (``DEFINITION=CONSTANTS``) on ``*HYPERELASTIC``;
``*VISCOELASTIC, TIME=PRONY`` with direct coefficients on ``*HYPERELASTIC``
or isotropic ``*ELASTIC``. OpenRadioss: ``/MAT/LAW42`` (``OGDEN``, card layout
of the public Reference Guide; Radioss writes `\mu_p/\alpha_p` where Abaqus
writes `2\mu_p/\alpha_p^2`, converted; ``Iform`` 1 and 2; its Prony terms are
mapped as shear Maxwell branches on the long-term Ogden spring and reported
as an approximation, the finite-strain form being undocumented; checked
against OpenRadioss single bricks, ``verif/crash/hyperelastic/or_law42.py``:
the starter reads the cards as the reader does, the elastic law agrees to
1e-5 to 3e-3 in dilatation, uniaxial strain and stress and simple shear, the
Prony terms to 1.2 % in uniaxial tension and 4.8 % (principal stresses) in
simple shear to `\gamma = 0.8`, 0.4 % at `\gamma = 0.13`);
``/MAT/LAW34`` (``BOLTZMAN``, linear viscoelastic shear with one term,
without the air pressure of the foam form); ``/MAT/LAW69`` is refused (its
coefficients are fitted from test curves by the starter).

Verification: ``verif/crash/hyperelastic`` (single C3D8R elements of every
form in uniaxial tension and compression, equibiaxial tension, simple shear
and hydrostatic compression; Prony relaxation and cyclic tests; a rubber pad
struck by a rigid plate), see :doc:`explicit_verification`.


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
- Lapczyk, I. and Hurtado, J. A. (2007). Progressive damage modeling in
  fiber-reinforced materials. Composites Part A, 38(11), 2333-2341.
  https://doi.org/10.1016/j.compositesa.2007.01.017
- Matzenmiller, A., Lubliner, J. and Taylor, R. L. (1995). A constitutive
  model for anisotropic damage in fiber-composites. Mechanics of Materials,
  20(2), 125-152. https://doi.org/10.1016/0167-6636(94)00053-0
- Hashin, Z. (1980). Failure criteria for unidirectional fiber composites.
  Journal of Applied Mechanics, 47(2), 329-334.
  https://doi.org/10.1115/1.3153664
- Puck, A. and Schuermann, H. (2002). Failure analysis of FRP laminates by
  means of physically based phenomenological models. Composites Science and
  Technology, 62(12-13), 1633-1662.
  https://doi.org/10.1016/S0266-3538(01)00208-1
- Tsai, S. W. and Wu, E. M. (1971). A general theory of strength for
  anisotropic materials. Journal of Composite Materials, 5(1), 58-80.
  https://doi.org/10.1177/002199837100500106
- Ogden, R. W. (1972). Large deformation isotropic elasticity - on the
  correlation of theory and experiment for incompressible rubberlike solids.
  Proceedings of the Royal Society of London A, 326, 565-584.
  https://doi.org/10.1098/rspa.1972.0026
- Arruda, E. M. and Boyce, M. C. (1993). A three-dimensional constitutive
  model for the large stretch behavior of rubber elastic materials. Journal
  of the Mechanics and Physics of Solids, 41(2), 389-412.
  https://doi.org/10.1016/0022-5096(93)90013-6
- Yeoh, O. H. (1993). Some forms of the strain energy function for rubber.
  Rubber Chemistry and Technology, 66(5), 754-771.
- Ogden, R. W. and Roxburgh, D. G. (1999). A pseudo-elastic model for the
  Mullins effect in filled rubber. Proceedings of the Royal Society of London
  A, 455, 2861-2877. https://doi.org/10.1098/rspa.1999.0431
- Simo, J. C. (1987). On a fully three-dimensional finite-strain
  viscoelastic damage model: formulation and computational aspects. Computer
  Methods in Applied Mechanics and Engineering, 60(2), 153-173.
  https://doi.org/10.1016/0045-7825(87)90107-1
- de Souza Neto, E. A., Peric, D., Dutko, M. and Owen, D. R. J. (1996).
  Design of simple low order finite elements for large strain analysis of
  nearly incompressible solids. International Journal of Solids and
  Structures, 33(20-22), 3277-3296. https://doi.org/10.1016/0020-7683(95)00259-6
- Dassault Systemes (2023). Abaqus Theory Guide: Hyperelastic material
  behavior; Finite-strain viscoelasticity. Abaqus Analysis User's Guide: Time
  domain viscoelasticity.
- Altair Engineering (2023). Radioss Reference Guide: /MAT/LAW42 (OGDEN),
  /MAT/LAW34 (BOLTZMAN), /MAT/LAW69. https://help.altair.com/hwsolvers/rad/
