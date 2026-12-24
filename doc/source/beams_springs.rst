Beams, springs and joints
=========================

Beams, springs and joints are element blocks like shells and solids, so the
rigid bodies that own their nodes collect their forces like any other element
force. They run in torch.


Beams
-----

:class:`~crashproof.explicit.beam.Beam` is a two-node resultant beam
(``/PROP/BEAM`` type 3), corotational in the manner of Belytschko, Schwer
and Klein (1977), with Timoshenko shear, elastic or with Johnson-Cook
plasticity in the force and moment resultants (global plasticity). Use it for
frames, stiffeners and reduced models. The OpenRadioss reader builds it from
``/BEAM``; the Abaqus reader does not map beams.

Trusses and beams with integration points over the section are not available.


Springs
-------

:class:`~crashproof.explicit.spring.Spring4` (``/PROP/SPRING``, axial) and
:class:`~crashproof.explicit.spring.Spring13` (``/PROP/SPR_BEAM``, six
uncoupled laws in a corotational frame), each degree of freedom with a
:class:`~crashproof.explicit.spring.SpringLaw`: linear, or a curve with the
OpenRadioss hardening flags, rate factors and failure. For connectors,
bolts and lumped devices. With zero mass a ``Spring4`` is massless (Abaqus
``SPRINGA``/``DASHPOTA``, OpenRadioss ``/PROP/SPRING`` with mass 0), and
so is a ``Spring13`` with zero mass and zero inertia; the time step is
that of the relative coordinate of the nodes it connects,
:func:`~crashproof.explicit.spring.massless_dt` (as for the massless
fasteners), for ``Spring13`` the smaller of the translational bound (nodal
masses) and the rotational one (nodal rotary inertias, rotational
stiffness plus `L^2` times the shear stiffness).


Joints
------

:class:`~crashproof.explicit.joints.KJoint2` (``/PROP/KJOINT2``): penalty
joints between two nodes, usually of two rigid bodies: spherical,
revolute, cylindrical, planar, translational, Oldham, fixed and free
(the universal joint is not implemented).


References
----------

- Belytschko, T., Schwer, L. and Klein, M. J. (1977). Large displacement,
  transient analysis of space frames. International Journal for Numerical
  Methods in Engineering, 11(1), 65-84.
  https://doi.org/10.1002/nme.1620110108
