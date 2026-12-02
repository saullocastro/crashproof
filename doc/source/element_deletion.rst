Element deletion
================

An element is deleted when its material has failed or when its geometry has
become invalid. A deleted element keeps its nodes, which may belong to other
elements, but it contributes no stress, no internal force and no bulk
viscosity from then on. The
flags are ``ipact`` (active points) and ``eact`` (active elements) of the
solver; deletion is permanent. From the increment after its deletion the
state of the element is frozen: no material update, so its state variables,
material frame, dissipated energy and integrated strain keep their last
values, and ALLPD keeps the energy it dissipated. Both rules below, and the
freezing, are applied in the torch and the fused increments alike.


Material failure: the deletion flag
-----------------------------------

A material with a deletion flag (``delete_sdv``, SDV 31 of ``ccf3d``, from
``*Depvar, delete=31``) marks a point as failed when the flag falls to 0.
The rule of the element is set by ``Model.del_mode``:

* ``'any'`` (default): the element is deleted as soon as **one** of its
  eight points is flagged;
* ``'all'``: the element is deleted when all its points are flagged.

The default reproduces Abaqus/Explicit with C3D8 elements and a VUMAT. This
was established on a single ``ccf3d`` element in bending, whose top points
fail first: Abaqus deleted the element at `t = 5.21 \times 10^{-5}` s, when
one point had its flag at 0 and the fibre damage `d_1` of the other points
was between 0.73 and 0.98. With ``'any'`` the solver deleted it at
`5.20 \times 10^{-5}` s and matched the force afterwards; with ``'all'`` it
did not. Until its element is deleted, a flagged point keeps zero stress.


Inverted points
---------------

The second rule deletes an element when the Jacobian determinant at any of
its points on the current configuration falls to a fraction of its
reference value,

.. math::
    :label: ed-inv

    \det \boldsymbol{J}_g \le j_{del} \, \det \boldsymbol{J}_{0,g}
    \quad \text{for some } g,

with `j_{del}` = ``Model.jdel`` (0 by default: the point has inverted) and
``Model.del_inverted`` = ``True`` (default). This is not a feature of the
Abaqus model; it was added because an inverted element makes the analysis
invalid: a point with a negative volume has no physical meaning.

It was found on the unnotched coupon. The nylon points in its crush zone
were compressed steadily, their smallest `\det \boldsymbol{J} / \det
\boldsymbol{J}_0` falling from 0.7 at `t = 2.5 \times 10^{-3}` s to 0 at
`5.1 \times 10^{-3}` s; about twenty nylon points then inverted while their
elements were still active. Their plastic dissipation grew without bound
(``ALLPD`` 14,400 against ``ALLWK`` 1,060, in the units of the deck) and the
state became non-finite at `t = 7.25 \times 10^{-3}` s. The model is that of
Abaqus, with a perfectly plastic nylon and no section controls; Abaqus
followed another post-peak path on that coupon, and would have stopped at
an inverted element. Deleting inverted elements lets the analysis
continue past a local collapse that the model cannot represent. The rule is
inactive in every analysis that Abaqus completes with intact elements, and
``tests/test_inversion_guard.py`` checks it in both solvers.

With `j_{del} > 0` an element is deleted before it inverts, at a chosen
compression of a point.
