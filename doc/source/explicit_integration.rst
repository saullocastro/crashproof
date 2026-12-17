Explicit time integration
=========================

The equations of motion :eq:`ov-motion` are integrated with the central
difference method in the form used by Abaqus/Explicit: displacements and
accelerations at the increments `n`, velocities at the half increments
`n + 1/2`. With a lumped mass matrix every increment is explicit: no system
of equations is solved, and the cost is that of one evaluation of the
internal forces. This chapter describes the update of the nodal values, the
prescribed degrees of freedom and their reactions, the amplitude, and the
choice of the increment with mass scaling. The increment is
:meth:`crashproof.solver.Solver.step` in the torch reference and the
predictor and force routines of ``csrc/fex_core.h`` in the fused one, see
:doc:`implementation`.


Central differences with half-step velocities
---------------------------------------------

With the increments `\Delta t_{n+1} = t_{n+1} - t_n` (``dt``) and
`\Delta t_n` (``dt_prev``), one increment of the free degrees of freedom
reads

.. math::
    :label: ei-cd

    \boldsymbol{v}_{n+1/2} &= \boldsymbol{v}_{n-1/2}
        + \frac{\Delta t_{n+1} + \Delta t_n}{2} \, \boldsymbol{a}_n \\
    \Delta \boldsymbol{u} &= \Delta t_{n+1} \boldsymbol{v}_{n+1/2}, \qquad
    \boldsymbol{u}_{n+1} = \boldsymbol{u}_n + \Delta \boldsymbol{u} \\
    \boldsymbol{a}_{n+1} &= -\boldsymbol{M}^{-1}
        \boldsymbol{f}_{int}(\boldsymbol{u}_{n+1})

The internal force `\boldsymbol{f}_{int}` is computed from the stresses
updated with the displacement increment `\Delta \boldsymbol{u}` (``du``),
see :doc:`c3d8_element` and :doc:`kinematics_frames`. The first increment
starts from rest, `\boldsymbol{v}_{-1/2} = \boldsymbol{a}_0 = \boldsymbol{0}`,
with `\Delta t_0 = 0`. The solver keeps `\Delta t` fixed during the
analysis, except for the last increment, which is shortened to end at the
step time ``T``.

The mass matrix is the row-sum lumped mass: the mass of node `a` is

.. math::
    :label: ei-mass

    m_a = \sum_e \sum_{g=1}^{8} N_a(\boldsymbol{\xi}_g) \,
          \rho_e^s \, \det \boldsymbol{J}_{0,g},

where `\boldsymbol{\xi}_g` are the eight Gauss points of unit weight,
`\det \boldsymbol{J}_{0,g}` the Jacobian determinant of the reference
configuration and `\rho_e^s` the density of the element after mass scaling.
A node without mass raises an error when the solver is built.


Prescribed degrees of freedom and reactions
-------------------------------------------

A prescribed degree of freedom follows
`\bar{u}(t) = A(t) \, \bar{u}_1`, with the value at amplitude one,
``presc_val`` (`\bar{u}_1`), and the amplitude `A(t)`. Instead of
integrating its acceleration, its half-step velocity is chosen so that the
displacement at the end of the increment is exact:

.. math::
    :label: ei-presc

    v_{n+1/2} = \frac{A(t_{n+1}) \, \bar{u}_1 - u_n}{\Delta t_{n+1}},
    \qquad u_{n+1} = A(t_{n+1}) \, \bar{u}_1 .

Its acceleration is the second derivative of the prescribed motion,
`\bar{a}_{n+1} = \ddot{A}(t_{n+1}) \, \bar{u}_1`, and its reaction is the
force needed to impose that motion on the node,

.. math::
    :label: ei-reaction

    r_{n+1} = f_{int, n+1} + m \, \bar{a}_{n+1} .

The reactions of the nodes of a group are summed in
:meth:`crashproof.solver.Solver.history`, e.g. the force of a grip, see
:doc:`boundary_conditions`. Including the inertial term `m \bar{a}`, and not
only `f_{int}`, matters early in the step, where the grip accelerates.


Smooth-step amplitude
---------------------

The coupon decks load the grips with the Abaqus ``SMOOTH STEP`` amplitude
from `(0, 0)` to `(T_A, 1)`, :func:`.smooth_step`: with `s = t / T_A`,

.. math::
    :label: ei-smooth

    A = s^3 (10 - 15 s + 6 s^2), \qquad
    \ddot{A} = \frac{60 s - 180 s^2 + 120 s^3}{T_A^2},
    \qquad 0 < s < 1,

and `A = 0` before, `A = 1` after. The amplitude has zero velocity and
zero acceleration at both ends, so the grip starts and stops without a jump
of the inertial forces. The amplitude time ``T_amp`` is read from the deck;
it defaults to the step time.


Stable increment
----------------

Central differences are conditionally stable. The increment is taken from
the element bound of the stable increment on the reference geometry,
:meth:`crashproof.solver.Solver.stable_dt`:

.. math::
    :label: ei-dt

    \Delta t = \beta \left( \sqrt{1 + b_1^2} - b_1 \right)
    \min_e \frac{L_e^{FB}}{c_e^{max}}, \qquad
    c_e^{max} = \sqrt{\frac{M_e^{max}}{\rho_e^s}},

with the factor `\beta` (``dt_factor``, 0.9 by default), the linear bulk
viscosity parameter `b_1` (:doc:`bulk_viscosity`), whose damping lowers the
stability limit by the factor in brackets, the Flanagan-Belytschko length
`L_e^{FB}` of the element (:doc:`c3d8_element`), and the largest wave
modulus `M_e^{max}` of its material (``wave_modulus_max``): `\lambda + 2
\mu` for the isotropic materials, the largest diagonal stiffness for the
orthotropic material, and the largest eigenvalue of the undamaged stiffness
in Mandel form for ``ccf3d``, see :doc:`materials`. The increment is
computed once, when the solver is built, and kept for the whole analysis.

The increment need not equal that of Abaqus/Explicit: what has to agree is
the model, i.e. the mass, the stiffness, the bulk viscosity and the loading
rate. Abaqus estimates the wave speed of the user material with a modulus
far below the fibre-direction modulus of the layers (see below), while the
solver bounds it with the largest one; on an open-hole coupon deck, Abaqus
ran with its global estimator at about 5.4e-8 s and the solver at 4.1e-8 s.
The coupons of :doc:`verification` ran with `\Delta t` between 2.27e-8 s
and 4.09e-8 s.


Mass scaling
------------

The coupon decks use ``*Fixed Mass Scaling, type=BELOW MIN, dt=...``: the
density of every element whose own stable increment is below the target
`\Delta t^{ms}` (``mass_scaling_dt``) is multiplied once, before the
analysis, by

.. math::
    :label: ei-ms

    s_e = \left( \frac{\Delta t^{ms}}{\Delta t_e} \right)^2, \qquad
    \Delta t_e = f_e \left( \sqrt{1 + b_1^2} - b_1 \right)
    \frac{L_e}{\sqrt{M_e / \rho_e}},

:meth:`.Model.abaqus_element_dt` and :meth:`.Model.mass_scale_factors`.
The target sets the mass, not the increment: the increment of the analysis
is still :eq:`ei-dt`. The ingredients of :eq:`ei-ms` were identified on an
Abaqus data check of a coupon deck, by comparing the element stable
increments and mass-scaling factors that Abaqus reports with the formula:

* the factors times the row-sum lumped mass :eq:`ei-mass` give the mass
  change reported by Abaqus (+319.40 % on the open-hole coupon), so the
  lumped mass is the same;
* the modulus `M_e` is `\lambda + 2 \mu` for the nylon; for the user
  material, Abaqus derives a modulus of its own, 12,026.115 MPa for the
  properties of the coupons, found from the box-shaped elements, and stored
  as ``ms_modulus`` of :class:`crashproof.materials.ccf3d_mat.CCF3D`;
* for the user-material elements Abaqus scales to 0.95 of the target, the
  factor `f_e` (``ms_dt_factor``); `f_e = 1` for the other materials;
* the length `L_e` equals the Flanagan-Belytschko length for thin box
  elements, but not for thick or distorted ones, where the ratio of the two
  lies between 0.82 and 1.0.

Because of the last point, the formula reproduces Abaqus exactly only on
box-shaped meshes. For a reference deck, the element factors are therefore
read from an Abaqus data check run of that deck, converted to the element
order of the model by ``verif/emsf_to_npz.py`` and passed as ``ms_factor``
to :func:`.model_from_deck`, which stores them in ``ms_factor_override``.
On the notched strip of :doc:`verification` the exported factors give a mass
change of +419.408 % (Abaqus: 419.4 %), the formula +435 %. New meshes,
without an Abaqus run, use the formula with the Flanagan-Belytschko length.

The scaled density enters the mass and the wave speeds of :eq:`ei-dt` and
of the bulk viscosity.


References
----------

* Flanagan, D. P., and Belytschko, T. (1981). A uniform strain hexahedron
  and quadrilateral with orthogonal hourglass control. *International
  Journal for Numerical Methods in Engineering*, 17(5), 679-706.
  https://doi.org/10.1002/nme.1620170504
