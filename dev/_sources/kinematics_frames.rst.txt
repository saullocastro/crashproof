Kinematics and material frames
==============================

The materials are written as small-strain, rate-form updates: they receive
a strain increment and the old stress, both in a frame attached to the
material, and return the new stress in that frame, as the VUMAT interface of
Abaqus/Explicit does. Large rotations are handled outside the material, by
rotating the strain increment into the frame and the stress back out of it.
This chapter defines the corotational strain increment, the two frames used
(Green-Naghdi and Jaumann), and which material uses which.


Corotational strain increment
-----------------------------

At each integration point the solver forms the strain increment
`\Delta \boldsymbol{\varepsilon}_g` of :eq:`c3-G` and :eq:`c3-md`: the
symmetric part of the gradient of the displacement increment on the
midpoint configuration, with the mean-dilatation trace. With the frame
`\boldsymbol{T}_g`, a rotation whose columns are the material axes in global
coordinates at the end of the increment, the increment passed to the
material is

.. math::
    :label: kf-de

    \Delta \boldsymbol{e}_g = \boldsymbol{T}_g^\top \,
    \Delta \boldsymbol{\varepsilon}_g \, \boldsymbol{T}_g ,

stored in the order 11, 22, 33, 12, 23, 31 with tensor shear components
(:func:`.sym_to_voigt`, :func:`.rot_to_frame`). The material returns the
stress `\boldsymbol{s}_g` in the same frame and order, and the Cauchy
stress in global axes is

.. math::
    :label: kf-sig

    \boldsymbol{\sigma}_g = \boldsymbol{T}_g \, \boldsymbol{s}_g \,
    \boldsymbol{T}_g^\top
    + p^{bv} \boldsymbol{I}

(:func:`.voigt_to_sym`, :func:`.rot_from_frame`), with the bulk viscosity
stress `p^{bv}` of :doc:`bulk_viscosity`. The stresses kept in the state of
the solver, ``stress``, are those in the material frame; the increments are
also summed into ``le``, the integrated corotational strain, which is the
total strain that the VUMAT wrapper of ``ccf3d`` accumulates in its state
variables 25-30.

Because the stress is stored in a frame that rotates with the material, a
rigid rotation leaves it unchanged, and the update is objective. The frames
below differ in how `\boldsymbol{T}_g` is defined.


Green-Naghdi frame
------------------

For materials with ``frame = 'gn'`` the frame is the rotation of the polar
decomposition of the deformation gradient at the end of the increment,
applied to the material orientation `\boldsymbol{Q}` of the element
(``orient``, columns = local axes of ``*Orientation``):

.. math::
    :label: kf-gn

    \boldsymbol{F} = \boldsymbol{R} \boldsymbol{U}, \qquad
    \boldsymbol{T} = \boldsymbol{R}(\boldsymbol{F}_{n+1}) \, \boldsymbol{Q} .

This is the frame of the Green-Naghdi stress rate, in which the material
axes follow the rotation `\boldsymbol{R}` of the polar decomposition (Dienes,
1979). The torch solver computes `\boldsymbol{F}` from the reference
gradients, the fused one as the inverse of `\partial \boldsymbol{X} /
\partial \boldsymbol{x}`; both are the same tensor.

`\boldsymbol{R}` is computed by :func:`.polar_rotation` with the scaled
Newton iteration of Higham (1986),

.. math::
    :label: kf-newton

    \boldsymbol{R}_{k+1} = \frac{1}{2} \left( \gamma_k \boldsymbol{R}_k
    + \gamma_k^{-1} \boldsymbol{R}_k^{-\top} \right), \qquad
    \gamma_k = |\det \boldsymbol{R}_k|^{-1/3}, \qquad
    \boldsymbol{R}_0 = \boldsymbol{F},

with a fixed number of eight iterations. The iteration converges
quadratically once close to the rotation, and the determinant scaling
speeds up the first steps; for principal stretches between 0.5 and 2 the
eight iterations give a rotation orthogonal to 1e-13 (``tests/test_hex8.py``).
A fixed count avoids a convergence test, which on the GPU would need a
reduction and a synchronisation with the host at every increment.

Since `\boldsymbol{T}` depends only on the current configuration, no frame
is stored, and the stress of a point that has gone through a closed path of
rotations returns to its value.


Jaumann frame
-------------

For materials with ``frame = 'jaumann'`` the frame is integrated from the
spin of the increment, `\boldsymbol{W} = \mathrm{skew}\, \boldsymbol{G}_g`
of :eq:`c3-G`, with the midpoint rule of Hughes and Winget (1980):

.. math::
    :label: kf-hw

    \Delta \boldsymbol{R} = \left( \boldsymbol{I} - \tfrac{1}{2}
    \boldsymbol{W} \right)^{-1} \left( \boldsymbol{I} + \tfrac{1}{2}
    \boldsymbol{W} \right), \qquad
    \boldsymbol{T}_{n+1} = \Delta \boldsymbol{R} \, \boldsymbol{T}_n,
    \qquad \boldsymbol{T}_0 = \boldsymbol{Q} .

`\Delta \boldsymbol{R}` is exactly orthogonal for any skew `\boldsymbol{W}`.
The frame is a state variable of each point (``Tj``). Integrating the stress
in this frame corresponds to the Jaumann rate, the rate in the frame that
spins with the skew part of the velocity gradient.


Which material uses which frame
-------------------------------

.. list-table::
    :header-rows: 1

    * - Material
      - Frame
      - Reason
    * - ``ccf3d`` (:class:`crashproof.materials.ccf3d_mat.CCF3D`)
      - Green-Naghdi
      - the frame of the VUMAT interface of Abaqus/Explicit for solid
        elements with a material orientation; a single ``ccf3d`` element in
        simple shear, damaged to `d_6 = 0.999`, matched Abaqus/Explicit to
        2e-5 in the end force and in the stress in the material frame.
    * - orthotropic elastic (:class:`.ElasticOrtho`)
      - Green-Naghdi
      - same convention as the orthotropic layers with ``*Orientation``.
    * - isotropic elastic (:class:`.ElasticIso`) and J2 perfectly plastic
        (:class:`.J2PerfectPlastic`)
      - Jaumann
      - the frame of the built-in isotropic materials of Abaqus/Explicit
        without orientation, as the single-element check below supports.

The choice matters only under large shear with rotation. In simple shear to
`\gamma = 1` of a single nylon element, the shear force agreed with
Abaqus/Explicit to 2e-4 with either frame, while the normal force, a
second-order effect of the rotation, agreed to 5 % with the Jaumann frame and
22 % with the Green-Naghdi frame. The nylon therefore keeps the Jaumann
frame. On the nylon/orthotropic block of :doc:`verification` the force
through yield differed by 0.137 % (Jaumann) and 0.133 % (Green-Naghdi) from
Abaqus, so on that problem the frame is not the source of the difference.


References
----------

* Dienes, J. K. (1979). On the analysis of rotation and stress rate in
  deforming bodies. *Acta Mechanica*, 32(4), 217-232.
  https://doi.org/10.1007/BF01379008
* Higham, N. J. (1986). Computing the polar decomposition - with
  applications. *SIAM Journal on Scientific and Statistical Computing*,
  7(4), 1160-1174. https://doi.org/10.1137/0907079
* Hughes, T. J. R., and Winget, J. (1980). Finite rotation effects in
  numerical integration of rate constitutive equations arising in
  large-deformation analysis. *International Journal for Numerical Methods
  in Engineering*, 15(12), 1862-1867. https://doi.org/10.1002/nme.1620151210
