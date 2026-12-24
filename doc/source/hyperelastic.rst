Hyperelastic and viscoelastic solids
====================================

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
