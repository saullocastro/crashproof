Composites: layered shells and ply damage
=========================================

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
  orthotropic, and :class:`~crashproof.explicit.plane_stress.ElasticPlaneStress`, isotropic;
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

.. _section-shear:

Transverse shear stiffness of a section
---------------------------------------

A shell with one shear strain through its thickness needs a stiffness that stands for the real, uneven distribution of the shear. The
shells take

.. math::
    \boldsymbol Q = k\,t\,\bar{\boldsymbol G}\,\boldsymbol\gamma, \qquad \bar{\boldsymbol G} = \sum_k h_k\,\boldsymbol G_k ,

the mean transverse shear moduli of the plies times the factor ``shear_factor``, 5/6 by default. The factor 5/6 belongs to the parabola of a
homogeneous section. In a sandwich the core carries the shear force and the stiff faces fill the mean: the right factor of a panel with foam
core is often below 0.05, and with 5/6 the shear deformation is lost. Deflections come out too small and frequencies too high.

``shear_factor='section'`` computes the stiffness from the plies:

.. code-block:: python

    ShellQEPH(conn, t, LayeredSection([Ply(1., 0., face), Ply(18., 0., core), Ply(1., 0., face)]), shear_factor='section')

:class:`~crashproof.explicit.interlaminar.TransverseShear` gives the shear stresses from equilibrium for a shear force in each of the two
directions of the layup; equal shear energy then gives a 2 x 2 stiffness, as Rolfes and Rohwer (1997) do. The shell turns it into the axes of each
element. The two directions are independent, as a honeycomb needs, and the result does not depend on the numbering of the nodes. A shell of one
material keeps 5/6. The option exists in the four shell classes, in torch and compiled, and in all ways to run. ``section.given_shear`` replaces the computed stiffness by
a measured one.

**What it does not follow.** The stiffness is the elastic one of the start. Yielding and damage of the plies do not reduce it, as with a number; the shear
force falls only when the element is deleted. With ``ithick`` the stiffness is proportional to the current thickness. The hourglass
control and the drilling stiffness use the mean factor `k = \operatorname{tr}\boldsymbol K/(t\operatorname{tr}\bar{\boldsymbol G})`.

**Time step.** The time step of the shells is that of the membrane waves. A sandwich has up to three times the bending stiffness of a homogeneous
section of the same membrane stiffness, and a number as ``shear_factor`` can make it many times too stiff in shear, so that in an element about as thick as long a bending or
shear mode is the fastest one. The set-up of every layered shell computes the highest frequency of each element from its elastic stiffness and lumped masses, and where a bending or
shear mode governs it reduces the step to the stability limit `2/\omega` (:func:`~crashproof.explicit.section_shear.dt_factor`), before the safety
factor. Thin elements, in which a membrane mode governs, keep their step.

**Warning.** The set-up warns once for each block whose stiffness is more than twice, or less than half, that of its section in a direction, and names
both factors. The limit of 2 comes from 1016 layups of 0, 90 and 45 degree plies in six materials: the ratio with 5/6 stays below 1.72 for glass, aramid, fabric and two
usual carbon plies, and reaches 2.02 only for a high-modulus carbon (290 GPa) in one kind of layup. A sandwich with a foam core has 10 to 100. Laminates of metal sheets and glass plies have 2.1 to 2.5 and
warn too (``verif/crash/section_shear/threshold.py``).

**Verification.** Simply supported sandwich strips with a core of different moduli in its two directions, spans of 10 and 20 thicknesses, against the
beam with bending and shear deformation, `\delta = PL^3/(48D) + PL/(4S)` and `\omega^2 = (\pi/L)^4 D/(m(1 + \pi^2 D/(L^2S)))` with `S = G_c d^2/t_c`:

.. list-table::
    :header-rows: 1

    * - Span, direction of the core
      - deflection, ``'section'``
      - deflection, 5/6
      - frequency, ``'section'``
      - frequency, 5/6
    * - 200 mm, 100 MPa
      - 0.999
      - 0.354
      - 1.000
      - 1.583
    * - 200 mm, 40 MPa
      - 0.998
      - 0.176
      - 1.000
      - 2.207
    * - 400 mm, 100 MPa
      - 0.999
      - 0.672
      - 1.000
      - 1.183
    * - 400 mm, 40 MPa
      - 0.999
      - 0.445
      - 1.000
      - 1.423

(values divided by the closed form, the same to 3 digits for the four shell classes, ``verif/crash/section_shear/beam.py``). An explicit three-point bending run of the short strip gives 0.998. The highest element frequencies agree with those of the stiffness matrix assembled from the element forces within 0.7 % where they govern.

Reference: R. Rolfes, K. Rohwer, Improved transverse shear stresses in composite finite elements based on first order shear deformation
theory, International Journal for Numerical Methods in Engineering 40 (1997) 51-60.

The section reproduces classical lamination theory to round-off on
distorted meshes. Delamination is modelled with cohesive elements between
shell layers or cohesive contact (:doc:`cohesive_zone`).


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

**Known limit: matrix tension by the Poisson effect alone.** Fibre tension in a ply that cannot contract gives a transverse stress without transverse strain.
If this starts matrix tension (`\varepsilon_{22} \le 0`, no shear, `\varepsilon_{11} > Y_T / (\nu_{12} E_2)` before the fibres fail: glass rather than carbon), the
equivalent displacement at the start is zero, so the ply keeps its transverse stress while `\varepsilon_{22} \le 0` and loses it at once afterwards, whatever the fracture energy is.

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
  :doc:`failure`): elements whose time step falls below a fraction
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
blocks (Hashin and the closed form of Puck; :doc:`compiled_blocks`), which give the same
results to round-off and keep the same state variables. Not included: the
weakening of inter-fibre failure by `\sigma_1` (`\eta_{w1}`), Puck's fibre
failure with fibre properties and damage of the transverse shear stiffness.


References
----------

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
