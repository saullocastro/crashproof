Materials
=========

The coupons have two materials: the continuous-fibre layers, modelled with
the damage model ``ccf3d`` as an Abaqus user material (VUMAT), and the nylon
walls, isotropic elastic - perfectly plastic. Isotropic and orthotropic
elasticity are available for tests and for blocks of the verification. This
chapter describes the interface that every material implements, the three
built-in materials of :mod:`crashproof.materials.basic`, and ``ccf3d``.


Material interface
------------------

A material is an object with the attributes

* ``rho``, the (unscaled) density;
* ``frame``, ``'gn'`` or ``'jaumann'``, see :doc:`kinematics_frames`;
* ``nsdv``, the number of state variables per integration point, and
  ``sdv0``, optional initial values;
* ``delete_sdv``, the zero-based index of the state variable that flags a
  deleted point, or ``None``, see :doc:`element_deletion`;
* ``wave_modulus_max``, the largest modulus, which bounds the wave speed in
  the stable increment :eq:`ei-dt`, and ``wave_modulus``, the modulus of
  the bulk viscosity and of the mass scaling, see :doc:`bulk_viscosity`;

and the method ``update(de, s0, sv, dt, charlen) -> (s1, sv1, ener)``,
vectorised over `n` points: the strain increment ``de`` and the old stress
``s0`` (`n` x 6, order 11, 22, 33, 12, 23, 31, tensor shear strains, in the
material frame), the state ``sv`` (`n` x ``nsdv``), the increment ``dt``
and the characteristic length ``charlen`` (`n`), see :doc:`c3d8_element`.
It returns the new stress, the new state and ``ener``, the cumulative
dissipated energy per unit reference volume, from which ``ALLPD`` (plastic
materials) or ``ALLDMD`` (damage materials, class attribute
``dissipation = 'damage'``, the ``ccf3d`` VUMAT) is summed, see
:doc:`energies`. The solver calls ``update`` once per material
group with all the points of its elements.

The fused increment does not call these objects: it implements the same
four materials in C++ (``material`` in ``csrc/fex_core.h``) and reads their
constants from the objects when it is built, see :doc:`implementation`.
Other materials run only in the torch solver.

:func:`.make_material` creates the built-in materials from the deck
(``*Elastic``, ``*Plastic``, ``*Density``); a ``*User Material`` is created
by the ``user_factory`` passed to :func:`.model_from_deck`.


Isotropic and orthotropic elasticity
------------------------------------

:class:`.ElasticIso` updates the stress with the Lamé constants of `E` and
`\nu` (:func:`.lame`),

.. math::
    :label: mt-iso

    \boldsymbol{s}_1 = \boldsymbol{s}_0 + 2 \mu \Delta \boldsymbol{e}
    + \lambda \, \mathrm{tr}(\Delta \boldsymbol{e}) \boldsymbol{I},

in the Jaumann frame. :class:`.ElasticOrtho` updates
`\boldsymbol{s}_1 = \boldsymbol{s}_0 + \boldsymbol{C} \Delta
\boldsymbol{\gamma}`, with the stiffness `\boldsymbol{C}` the inverse of
the compliance of the nine engineering constants of ``*Elastic,
type=ENGINEERING CONSTANTS`` and `\Delta \boldsymbol{\gamma}` the increment
with engineering shear strains, in the Green-Naghdi frame of the element
orientation. Both are hypoelastic: the stress is the sum of the increments,
which for large strains differs from a hyperelastic law. In simple shear of a
single orthotropic element at 30 degrees to `\gamma = 0.5`, the stress of
Abaqus/Explicit for its built-in orthotropic material differed by 0.85 %; it
lies between the incremental form and a total logarithmic-strain form. The
coupons do not use this material.


Elastic - perfectly plastic nylon
---------------------------------

:class:`.J2PerfectPlastic` is isotropic elasticity with the von Mises yield
condition at the yield stress `\sigma_y` and no hardening, the
``*Plastic`` table of the decks with a single row. The update is the radial
return: with the elastic trial stress `\boldsymbol{s}^{tr}` of
:eq:`mt-iso`, its mean stress `p`, deviator `\boldsymbol{s}'` and von Mises
stress `q = \sqrt{3/2 \; \boldsymbol{s}' : \boldsymbol{s}'}`,

.. math::
    :label: mt-j2

    \boldsymbol{s}_1 = p \boldsymbol{I} + \frac{\sigma_y}{q}
    \boldsymbol{s}', \qquad
    \Delta \bar{\varepsilon}^p = \frac{q - \sigma_y}{3 \mu}
    \qquad \text{if } q > \sigma_y,

and `\boldsymbol{s}_1 = \boldsymbol{s}^{tr}` otherwise. The state variables
are the equivalent plastic strain (PEEQ) and the dissipated energy per unit
volume, incremented by `\sigma_y \Delta \bar{\varepsilon}^p`. The material
is updated in the Jaumann frame.

The perfectly plastic nylon is the reason for two features of the solver:
the mean dilatation of the element (:doc:`c3d8_element`), because plastic
flow is isochoric, and the deletion of inverted elements
(:doc:`element_deletion`), because a crushed nylon point can be compressed
without limit.


The ccf3d damage model
----------------------

``ccf3d`` is the continuum damage model of the continuous-fibre layers, a
material point routine ``ccfcore`` with an Abaqus/Explicit VUMAT wrapper,
written in Fortran in the project that uses this solver. The solver contains
two ports of it: :mod:`crashproof.materials.ccf3d` in torch, vectorised over
points, and ``csrc/ccf3d.cuh`` in scalar C++ for the host and the device.
:class:`crashproof.materials.ccf3d_mat.CCF3D` wraps the torch port as a solver
material. Both ports keep the order of the floating-point operations of the
Fortran. The description below follows the formulation of the user
material; the equations and their sources are given with the functions of
:mod:`crashproof.materials.ccf3d`.

**Constitutive law.** The model extends the plane-stress damage model of
Maimí et al. (2006) to solid elements, with the three-dimensional failure
criteria of LaRC04 (Pinho et al., 2005). In the material axes (1 fibre, 2
in-plane transverse, 3 through the thickness), the strain is related to the
stress by a damaged compliance with damage variables on its diagonal only:
`d_1` degrades `E_1`, `d_2` degrades `E_2`, `d_3` degrades `E_3`, and `d_6`
degrades the three shear moduli. Each of `d_1`, `d_2`, `d_3` takes its
tensile or compressive value according to the sign of the corresponding
effective normal stress. The effective stress `\hat{\boldsymbol{\sigma}}`
is computed from the strain at the end of the increment with the damage of
the start of the increment in the Poisson coupling, and the stress is
`\boldsymbol{\sigma} = \boldsymbol{D} \hat{\boldsymbol{\sigma}}`, with
`\boldsymbol{D} = \mathrm{diag}(1 - d_1, 1 - d_2, 1 - d_3, 1 - d_6, 1 - d_6,
1 - d_6)`. The update is explicit in the damage: no iteration.

**Damage onset.** Four loading functions, homogeneous of degree one in
`\hat{\boldsymbol{\sigma}}`, are compared with their thresholds:

* fibre tension, `\phi_{1+} = \hat{\sigma}_{11} / X_T`;
* fibre kinking, for `\hat{\sigma}_{11} < 0`: the stresses are rotated to
  the kink plane and to the misaligned frame of the angle `\varphi_C`, which
  follows from `X_C`, `S_L` and the friction coefficient `\eta_L`, and the
  kinking criterion is evaluated there; the kink plane is frozen once
  kinking has started;
* matrix cracking, `\phi_{2+}` or `\phi_{2-}`: the largest value over the
  planes containing the fibres, at the angle `\alpha \in [0, \pi)` from the
  2 axis, of a quadratic interaction of the tractions on the plane, with
  Mohr-Coulomb friction when the normal traction is compressive. The
  maximum is searched on a grid of 1 degree refined by a parabola, and the
  fracture angle in pure transverse compression `\alpha_0` is always
  tested; the search is skipped when an upper bound of `\phi_2` over all
  planes, from the Mohr circle of the 2-3 stresses, does not exceed the
  thresholds. The mode is tensile if the normal traction on the critical
  plane is non-negative.

**Damage evolution.** The thresholds `r_N` are the largest values reached by
the loading functions (at least 1; compressive damage also raises the
tensile thresholds), so damage is irreversible. Each damage variable
follows the exponential law

.. math::
    :label: mt-dlaw

    d_M = \min \left\{ 1 - \frac{1}{r_N} \exp \left[ A_M (1 - r_N) \right],
    \; d_{max} \right\},

with `d_6` combining the shear damage of the matrix with the fibre tension
damage, and the cap `d_{max}` (0.999 in the coupons) keeping the damaged
stiffness positive.

**Crack band regularisation.** The energy dissipated per unit volume in
each of the five modes (fibre tension and compression, matrix tension and
compression, shear) is the fracture energy over the characteristic length
`l`, which gives

.. math::
    :label: mt-A

    A_M = \frac{2 \, l \, X_M^2}{2 E_M G_M - l X_M^2},

with the strength `X_M`, modulus `E_M` and fracture energy `G_M` of the
mode. `l` is the characteristic length passed by the solver, `V^{1/3}` of
the current element (:doc:`c3d8_element`), unless the property ``l`` is
non-zero. `A_M > 0` requires `l \le 2 E_M G_M / X_M^2` (no snap-back of the
local response); if the condition is violated, the routine uses an almost
instantaneous drop of the stress and sets a flag in a state variable.

**Interface.** The 23 properties are, in order: `E_1, E_2, E_3, \nu_{12},
\nu_{13}, \nu_{23}, G_{12}, G_{13}, G_{23}, X_T, X_C, Y_T, Y_C, S_L,
G_{1+}, G_{1-}, G_{2+}, G_{2-}, G_6, \alpha_0` (degrees), the viscosity
`\eta` of an optional viscous regularisation of the thresholds,
`d_{max}` and the length override `l`. The routine ``ccfcore`` works in the
order 11, 22, 33, 12, 13, 23 with engineering shear strains;
:class:`crashproof.materials.ccf3d_mat.CCF3D` converts from and to the order
of the solver. The 31 state variables per point are:

.. list-table::
    :header-rows: 1
    :widths: 15 85

    * - SDV
      - Content
    * - 1-4
      - thresholds `r_{1+}, r_{1-}, r_{2+}, r_{2-}`
    * - 5-8
      - active damage variables `d_1, d_2, d_3, d_6`
    * - 9-12
      - `d_{1+}, d_{1-}, d_{2+}, d_{2-}`
    * - 13-15
      - loading functions `\phi_{1+}, \phi_{1-}, \phi_2` (output)
    * - 16-17
      - fracture plane angle `\alpha^*` and kink plane angle `\psi`, degrees
    * - 18-19
      - work and dissipated energy per unit volume
    * - 20
      - characteristic length used
    * - 21
      - snap-back flag
    * - 22-23
      - misalignment angles `\varphi_C` and `\varphi_0`, degrees (output)
    * - 24
      - fibre failure flag, 1 once `d_1 \ge 0.99`
    * - 25-30
      - total strain, the sum of the increments (``ccfcore`` order,
        engineering shear), kept by the VUMAT wrapper
    * - 31
      - deletion flag: 1 active, 0 once SDV 24 `\ge 0.5`

SDV 31 starts at 1, the value that the packaging call of Abaqus/Explicit
writes before the first increment (``sdv0``). The dissipated energy SDV 19
is the ``ener`` of the interface. For the stable increment, the
``wave_modulus_max`` of ccf3d is the largest eigenvalue of the undamaged
stiffness in Mandel form; for the bulk viscosity and the mass scaling, the
modulus is that of Abaqus, ``ms_modulus``, see :doc:`explicit_integration`.

**Search modes of the torch port.** In the torch port, only the points whose
bound exceeds the thresholds need the plane search. With
``search='compact'`` (default) they are gathered with ``torch.nonzero``,
which costs one synchronisation with the host per call on CUDA; with an
integer capacity the gather is into a buffer of fixed size, without
synchronisation, and an overflow flag tells whether some points were left
out. The C++ port evaluates the plane search of each point inside the
thread of its element and needs neither.

**Agreement with the Fortran.** On 28 recorded strain paths, the torch port
gives the stresses of the gfortran build of the user material to 5.3e-16 and
the state variables 1-24 to 1e-12, apart from output-only variables 13-17
where a stress component is round-off noise. The C++ port is bit-identical
to gfortran on the same paths on the host (no fast-math, no contraction into
fused multiply-adds). ``nvcc`` contracts `a b + c` into fused multiply-adds
by default, which changes the rounding; the environment variable
``FEX_NOFMAD`` builds the CUDA module with ``-fmad=false``.


References
----------

* Maimí, P., Camanho, P. P., Mayugo, J. A., and Dávila, C. G. (2006). A
  thermodynamically consistent damage model for advanced composites.
  NASA/TM-2006-214282, NASA Langley Research Center.
  https://ntrs.nasa.gov/citations/20060008658
* Pinho, S. T., Dávila, C. G., Camanho, P. P., Iannucci, L., and Robinson,
  P. (2005). Failure models and criteria for FRP under in-plane or
  three-dimensional stress states including shear non-linearity.
  NASA/TM-2005-213530, NASA Langley Research Center.
  https://ntrs.nasa.gov/citations/20050110223
