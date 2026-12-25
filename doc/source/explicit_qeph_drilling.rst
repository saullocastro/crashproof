.. _explicit-qeph-drilling:

QEPH drilling rotations
=======================

This page specifies the drilling rotations of the one-point QEPH shell,
:class:`~crashproof.explicit.shell4.ShellQEPH` with ``drilling_model='zhu'``
(or ``idrill=1``), the formulation behind ``Idrill = 1`` of OpenRadioss for
``Ishell = 24``. It follows Zhu and Zacharia (1996), whose equation numbers
are quoted as (Z.n). Where the paper leaves a choice open, the choice is
settled by black-box measurements of OpenRadioss latest-20260615 on single
elements and small cases; the OpenRadioss source was not read (it is
AGPL-3.0), and no convention below was taken from it.

The QEPH element itself (Zeng and Combescure 1998, with the transverse shear
and the projection of Belytschko and Leviathan 1994) is described in the
docstring of :class:`~crashproof.explicit.shell4.ShellQEPH`; the drilling
option adds terms to it and changes nothing else (in particular not the time
step).


Why drilling rotations
----------------------

Without them the rotation of a node about the shell normal has no stiffness:
it is a free degree of freedom that only beams, rigid bodies or kinks in the
surface load. The penalty of Abaqus/Explicit (``drilling=s``) ties the nodal
rotation to the rotation of the element, which is cheap but over-stiffens the
in-plane bending of a one-point element. Its stiffness is evaluated on the
initial area and thickness of the element (``drill_geometry='initial'``, the
default since 2026-12): on the current geometry, as before, the rate-form
spring creates energy when an element is crushed (Notes of
:class:`~crashproof.explicit.shell4.Shell4`). Zhu and Zacharia instead make the
drilling rotation a variable of the in-plane displacement field (Allman's
interpolation), so that it carries in-plane bending, and determine it by the
skew-symmetric part of the velocity gradient (Hughes and Brezzi). In a
one-point element almost all of this lives in the hourglass (non-constant)
part of the strain field.


Interpolation and drilling strain
---------------------------------

In the element (corotational) axes the in-plane velocity of the mid-surface
is the bilinear interpolation plus the Allman terms of the nodal drilling
rates `\omega_{zI}` (Z.9, Z.11):

.. math::
    \hat v_x \mathrel{+}= N_{xI}\,\omega_{zI}, \quad
    \hat v_y \mathrel{+}= N_{yI}\,\omega_{zI}, \qquad
    N_{xI} = \tfrac1{16}\big[\hat y_{IJ}(1+\xi_I\xi)(1-\eta^2)
        + \hat y_{IL}(1-\xi^2)(1+\eta_I\eta)\big],

`N_{yI}` the same with `-\hat x`, `J` the neighbour of node `I` on the edge
`\xi = \xi_I` and `L` the one on the edge `\eta = \eta_I` (Z.12). The
rotation about the normal is interpolated independently,
`\hat\omega_z = N_I \omega_{zI}` (Z.10), and the drilling strain rate is the
difference between the rotation of the material and that of the nodes (Z.23,
Z.76):

.. math::
    \dot d = \tfrac12\Big(\frac{\partial\hat v_y}{\partial\hat x}
        - \frac{\partial\hat v_x}{\partial\hat y}\Big) - \hat\omega_z ,
    \qquad \dot\sigma_{rz} = \gamma\,\dot d, \quad \gamma = k\,G

(Hughes-Brezzi constitutive law, Z.15, Z.20). The derivatives of the Allman
functions are expanded about the centre to first order in `\xi, \eta`
(Z.63-Z.66), with the Jacobian of the bilinear map linear in `\xi, \eta`
and its determinant taken at the centre, `J_0 = A/4`.

The generalised strain rates of the one-point element are split into a
constant part and the parts linear in `\xi` and `\eta` (Z.67-Z.77). The
drilling option adds to QEPH, per element:

* the Allman parts of the membrane hourglass strains: the `\omega_z`
  columns of `(\hat B^m)^\xi` and `(\hat B^m)^\eta` (Z.68b, c) in the normal
  rows, added to the QEPH coefficients `h^x q_1`, `h^y q_2` of the
  hourglass strains `\varepsilon_{xx}`, `\varepsilon_{yy}`;
* the in-plane shear hourglass: the shear rows of (Z.68b, c), translations
  (`b_{y\xi}\gamma_I v_{xI} + b_{x\xi}\gamma_I v_{yI}`, and the warping
  term of QEPH's `q_1, q_2`) and the Allman `\omega_z` terms, as two rates
  `\dot s_\xi, \dot s_\eta`;
* the twisting hourglass: the shear rows of the bending hourglass (Z.68e, f),
  `\dot k_\alpha = b_{y\alpha}\,\gamma\cdot\omega_y - b_{x\alpha}\,
  \gamma\cdot\omega_x` (`\alpha = \xi, \eta`);
* the drilling strain rates: constant (Z.77a) and linear (Z.77b, c);
* with ``drill_coupling='radioss'``, the drilling rotations in the constant
  membrane strain rates (see the open choice 1 below).

QEPH by itself keeps only the normal rows of its membrane and bending
hourglass strains (in-plane shear and twist hourglass dropped against
locking); the drilling rotations release that constraint (Z, Section 2.2),
and with them the shear and twisting rows are restored.


Stabilisation and stress update
-------------------------------

As in QEPH and in (Z.82-Z.86), the hourglass stresses are stored at the
mid-surface in the corotational axes and updated incrementally,
`\Delta S = \hat C(0)\,\dot q\,\Delta t`, and the nodal forces are
`B^T` times the generalised forces (Z.93), with
`\int\xi^2\,dA = \int\eta^2\,dA = A/3`:

=====================================  ==================================  ================================
rate                                   stress increment                    generalised force
=====================================  ==================================  ================================
membrane hourglass (with Allman part)  QEPH, `A_{11}`, `A_{12}`             `t\,\tfrac A3\,S`
in-plane shear hourglass `s_\alpha`     `(1 - e_1)\,G\,\Delta s_\alpha`     `t\,\tfrac A3\,S`
twisting hourglass `k_\alpha`           `(1 - e_1)\,G\,\Delta k_\alpha`     `\tfrac{t^3}{12}\tfrac A3\,S`
drilling, linear `d_\alpha`             `k G\,\Delta d_\alpha`               `t\,\tfrac A3\,S`
drilling, constant `d_0`                `k G\,\Delta d_0`                    `t A\,\sigma_{rz}`
=====================================  ==================================  ================================

`e_1` is the factor by which QEPH reduces the increments of its membrane
hourglass stresses in plasticity (0 while elastic; see
:class:`~crashproof.explicit.shell4.ShellQEPH`, Hourglass stresses); the
Allman parts are increments of the membrane hourglass stresses and are
reduced with them. The rates are evaluated with the velocities of the increment in
the element axes at the end of the increment (in-plane velocities turned
back by half the element rotation, as in QEPH), so a rigid motion gives no
drilling strain; the elastic energy of all hourglass and drilling stresses
is accumulated by the trapezoidal rule (``estab``, part of ``eint``; the
drilling stresses alone in ``edrill``). The block attribute ``hgd`` holds
the seven new stresses (shear `\xi, \eta`, drilling `\xi, \eta`, constant
drilling, twist `\xi, \eta`).

Warped elements: the projection of the velocities and forces removes only
the three rigid rotations (Z.48-Z.51), and the nodal rotations are mapped by
the drilling projection (Z.46): the components about the nodal
pseudo-normals become the drilling rates, the rest the bending rotations.
Without drilling, QEPH also removes the four nodal drilling rotations.


Parameters
----------

``drilling_model='zhu'`` (or ``idrill=1``) switches the option on;
``kdrill`` is the factor `k` of `\gamma = kG`, default ``1e-3`` (see below);
``drill_coupling`` is ``'none'`` (default, passes the patch test) or
``'radioss'`` (the constant-strain term of OpenRadioss, open choice 1); the
Abaqus penalty ``drilling`` and ``drilling_model='zhu'`` exclude each
other. :func:`~crashproof.explicit.from_radioss.model_from_radioss` maps
``Idrill = 1`` on QEPH parts to ``drilling_model='zhu'`` by default, with
``drill_coupling='radioss'`` under ``radioss_conventions`` (its default)
(``drilling=s`` selects the Abaqus penalty, ``drilling='off'`` none).
The compiled block (:mod:`~crashproof.explicit.fused_shell`,
``csrc/fex_shell.h``) has the same option and agrees with the torch block
to round-off.


Open choices and how they are settled
-------------------------------------

The paper describes an implicit code (LAGAMINE) and leaves the following
open, or chooses differently from OpenRadioss. Each was measured on single
elements: the in-plane and out-of-plane stiffness of one element (square,
rectangle, parallelogram, trapezoid-like quadrilateral; ``Idrill`` 0 and 1)
from prescribed small motions, column by column
(``verif/crash/shell4/drill_zhu_probe.py``), and the dynamic cases of
``verif/crash/shell4/drill_gap.py``.

1. **Drilling rotations in the constant membrane strain** (Z.68a,
   `N^0_{xI,\hat x}` etc.). The paper keeps them. For a rectangle they are
   the alternating pattern `h_I`, and with them the alternating drilling mode
   combined with a uniform stretch is a zero-energy mechanism of the single
   element (it changes only the strain at the centre, which the uniform
   stretch cancels, and its strain field is quadratic, which no hourglass
   term sees). OpenRadioss has no such coupling for parallelograms; for
   other shapes its coupling is exactly
   `-(J_1 N^\xi + J_2 N^\eta)/(3J_0)`, minus the mean over the element of
   the linear Allman strain field (`J = J_0 + J_1\xi + J_2\eta`; measured
   on a distorted quadrilateral and a trapezoid to 6e-5). With it, a uniform
   stress gives drilling moments at the interior nodes of an irregular patch
   (the membrane patch test with the rotations prescribed fails in the
   moments, 0.3 % of the nodal forces times the element size), and Cook's
   membrane is stiffer (2 x 2: 19.37, against 21.05 without, reference
   25.17). Both are implemented: ``drill_coupling='none'`` (default of the
   block; no drilling term in the constant strains, passes the patch test)
   and ``'radioss'`` (the OpenRadioss term; default of the deck reader for
   one-to-one comparisons). In both the alternating drilling mode of a
   parallelogram is free (one more zero-energy mode than the six rigid ones;
   without drilling all four drilling rotations are free), as in
   OpenRadioss.
2. **Drilling modulus** `\gamma = kG`. The paper uses `k = 1` and reports
   little sensitivity over `0.01G`-`100G`. OpenRadioss uses
   `k = 10^{-3}` (moment `G t A\,\theta/4000` per node for an element
   rotation `\theta` with fixed nodal rotations, independent of `t` and
   `A`): default ``kdrill = 1e-3``.
3. **Shear and twisting hourglass.** The paper's `\hat B^\xi, \hat B^\eta`
   have full rows; QEPH drops the shear rows. OpenRadioss with ``Idrill = 1``
   adds both, with the translational parts of Zhu and Belytschko-Leviathan,
   modulus `G` and weights `tA/3`, `t^3/12 \cdot A/3` (measured stiffness
   equal to 2e-5 relative). Implemented so.
4. **The tangent** `\hat C(0)` **of the hourglass stresses in plasticity**
   (Z.85: the tangent at the mid-surface). The increments of the shear and
   twisting hourglass stresses are reduced by the factor `1 - e_1` of the
   QEPH membrane hourglass (the Allman parts are membrane hourglass stresses
   and follow it anyway). This gave the smallest gap to OpenRadioss on the
   plastic cases among the candidates tried: no reduction, the mean or the
   smallest tangent ratio `\lambda_m`, `\lambda_b` of the points, the QEPH
   bending factor `1 - e_2` for the twist (plastic plate 8e-4 against
   2e-3 to 9e-3, distorted plastic bending 5e-3 against 1e-2 to 5e-2,
   tube 9e-4 against 3e-3).
   Single-element runs of OpenRadioss with ``Idrill = 1``
   (``verif/crash/shell4/qeph_hourglass_probe.py``, group ``drill``) confirm the
   factor for both and give two more rules: the shear and twist stresses enter
   the yield criterion of the hourglass stresses (as `3\sum_\alpha S_\alpha^2`)
   and the work that tells loading from unloading; see the Notes of
   :class:`~crashproof.explicit.shell4.ShellQEPH`.
5. **Hourglass damping** of the new terms: none (the free hourglass
   oscillations of a single element agree with OpenRadioss to 3e-6 in the
   displacements with none).
6. **Time step**: unchanged (OpenRadioss gives the same time step with
   ``Idrill`` 0 and 1; the highest frequency of an element changes by less
   than 0.2 %).
7. **The Jacobian** in (Z.66): the expansion keeps the linear terms of the
   Jacobian matrix and its determinant at the centre, `J_0`; this reproduces
   the measured stiffness of the distorted elements (keeping `J` linear, or
   dropping the linear terms of the matrix, does not).
8. **Warped elements**: the projection (Z.46, Z.48) is used as written; not
   measured on a single warped element. On the twisted beam of MacNeal and
   Harder (warped elements) OpenRadioss changes the tip deflection with
   ``Idrill = 1`` by -7.8e-4 and -4.9e-4, this implementation by -8e-5 and
   0; the remaining gap (7e-4) suggests a different treatment of warping
   that the paper does not settle.


Verification
------------

``tests/test_qeph_drilling.py``: the stiffness that ``Idrill = 1`` adds,
against OpenRadioss (square, rectangle, distorted quadrilateral, to 1e-4); zero-energy modes and
symmetry of the tangent; the stable time step; the membrane patch test of
MacNeal and Harder with free rotations (exact, rotations equal to the
rotation of the field, no drilling or hourglass stress); rigid rotation
(drilling stresses vanish with the rotation increment); the energy balance
of a free vibration; the compiled block against the torch block
(``tests/test_fused_shell.py``).

Against OpenRadioss ``Idrill = 1`` (``drill_gap.py``; ``max |ours - OR| /
max |OR|``, internal energy / displacements; ours with
``drill_coupling='radioss'``):

.. list-table::
    :header-rows: 1

    * - case
      - OpenRadioss Idrill 0
      - ours, no drilling
      - ours, Zhu
    * - free hourglass element
      - 0.65 / 0.25
      - 0.65 / 0.25
      - 6.4e-4 / 3.0e-6
    * - free hourglass element, distorted
      - 0.67 / 0.094
      - 0.67 / 0.094
      - 2.1e-4 / 5.0e-6
    * - distorted elastic plate
      - 4.7e-2 / 3.4e-2
      - 4.7e-2 / 3.4e-2
      - 5.7e-7 / 3.8e-7
    * - distorted elastic bending
      - 1.1e-2 / 1.5e-7
      - 1.1e-2 / 5.5e-7
      - 4.8e-7 / 5.5e-7
    * - distorted plastic bending
      - 5.6e-2 / 1.2e-3
      - 5.6e-2 / 1.2e-3
      - 5.0e-3 / 1.6e-3
    * - plastic plate impulse
      - 3.1e-2 / 6.0e-2
      - 3.1e-2 / 6.0e-2
      - 8.3e-4 / 2.5e-3
    * - small QEPH tube (IE / force history; mean force)
      - 1.7e-3 / 5.8e-3; -0.19 %
      - 1.7e-3 / 5.5e-3; -0.19 %
      - 1.8e-4 / 9.1e-4; +0.03 %

The elastic cases agree to the output precision; the plastic ones keep the
gap of the open choice 4. On the structural benchmarks of ``drill_bench.py``
(MacNeal-Harder straight cantilever regular, trapezoidal and parallelogram
meshes, Cook's membrane 2 x 2 to 16 x 16, Raasch hook, folded angle) the
results equal those of OpenRadioss ``Idrill = 1`` to 4e-6; on the twisted
beam (warped) to 7e-4. The structural benchmarks (MacNeal-Harder, Cook,
twisted beam, Raasch hook, folded angle, and the examples of Zhu and
Zacharia) are in ``verif/crash/shell4/drill_bench.py`` and
``drill_zhu_cases.py``.


References
----------

- Zhu, Y. and Zacharia, T., A new one-point quadrature, quadrilateral shell
  element with drilling degrees of freedom, Computer Methods in Applied
  Mechanics and Engineering, 136(1-2), 165-203, 1996.
  https://doi.org/10.1016/0045-7825(96)01059-6
- Allman, D. J., A compatible triangular element including vertex rotations
  for plane elasticity analysis, Computers & Structures, 19(1-2), 1-8, 1984.
- Hughes, T. J. R. and Brezzi, F., On drilling degrees of freedom, Computer
  Methods in Applied Mechanics and Engineering, 72(1), 105-121, 1989.
- Belytschko, T. and Leviathan, I., Physical stabilization of the 4-node
  shell element with one point quadrature, Computer Methods in Applied
  Mechanics and Engineering, 113(3-4), 321-350, 1994.
- Zeng, Q. and Combescure, A., A new one-point quadrature, general
  non-linear quadrilateral shell element with physical stabilization,
  International Journal for Numerical Methods in Engineering, 42(7),
  1307-1338, 1998.
