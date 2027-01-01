r"""
Compiled solid blocks (:mod:`crashproof.explicit.fused_solid`)
==============================================================

:class:`FusedHex8R`, :class:`FusedTShell8`, :class:`FusedTet4`, :class:`FusedTet10M`,
:class:`FusedPenta6` and :class:`FusedCohesive8` are
:class:`~crashproof.explicit.hex8r.Hex8R`, :class:`~crashproof.explicit.tshell.TShell8`,
:class:`~crashproof.explicit.tetpenta.Tet4`, :class:`~crashproof.explicit.tetpenta.Tet10M`,
:class:`~crashproof.explicit.tetpenta.Penta6` and :class:`~crashproof.explicit.cohesive.Cohesive8`
whose ``forces`` and ``stable_dt_current`` (Hex8R: with ``time_step`` resolved to
``'current'``, the default for inelastic materials) run in a compiled extension (``csrc/fex_solid.h``, one thread per
element, CPU with OpenMP or CUDA) instead of vectorised torch. The solver
(:class:`~crashproof.explicit.solver.CrashSolver`) is unchanged: it calls ``block.forces(solver,
dt)`` as for the torch blocks, and ``forces_dev`` in its device-time mode. The results equal
those of the torch blocks to round-off.

Each call runs two loops: the element loop updates the state of the block in place and writes
the nodal forces of each element into its own rows of a work array ``fe`` (ne, 8, 3); the node
loop then adds them to ``solver.fint`` node by node in the order of the flattened connectivity
(the order of ``index_add_`` in the torch blocks), so the sums do not depend on the thread
schedule and need no atomic operations.

Supported (:func:`why_not` gives the reason when a block is not):

* :class:`~crashproof.explicit.hex8r.Hex8R` and :class:`~crashproof.explicit.foam.Hex8RAxes`
  (exactly, not another subclass), all options of the block: hourglass control
  ``'viscous'``, ``'stiffness'``, ``'physical'`` (with ``icpre``) and ``'none'``; stress update
  ``'corotational'`` and ``'jaumann'``; gradients ``'fb'`` and ``'centre'``; both bulk-viscosity
  forms and both characteristic lengths; both ``bv_energy`` bookings (as in all the solid blocks
  below except Cohesive8); ``hg_plastic`` and ``hg_min``; the time step on the current
  geometry (``time_step``); erosion by the material flag and by inversion; the
  energies ``eint``, ``ehg``, ``evd``, ``edis``. Materials (exact types):
  :class:`~crashproof.explicit.hex8r.ElasticSolid`,
  :class:`~crashproof.explicit.solid_materials.J2JohnsonCookSolid` and
  :class:`~crashproof.explicit.tabulated.TabulatedJ2Solid` with a
  :class:`~crashproof.explicit.plane_stress.JohnsonCookHardening` or a
  :class:`~crashproof.explicit.tabulated.TabulatedHardening` (at most ``MAXRATE = 16`` curves),
  all options: pressure ``'radioss'`` and ``'hypo'``, return mapping ``'newton'`` and
  ``'linearised'``, strain rates ``vp`` 1, 2, 3, the strain-rate filter, the failure strain.
* :class:`~crashproof.explicit.tshell.TShell8` (exactly), all options (1 to 9 points through
  the thickness, ``gradient``, ``length``, ``erosion`` ``'any'``/``'all'``, ``hg_plastic``,
  ``hg_min``), the same materials as Hex8R; the time step on the current geometry.
* :class:`~crashproof.explicit.tetpenta.Tet4` (exactly), both pressures (``'element'``: its
  own kernel; ``'nodal'``, the average nodal pressure: the point-solid kernel in three passes,
  elements, nodal average, elements), both stress updates and bulk-viscosity forms, erosion;
  the same materials as Hex8R.
* :class:`~crashproof.explicit.tetpenta.Tet10M` and :class:`~crashproof.explicit.tetpenta.Penta6`
  (exactly), all options (``volumetric`` ``'point'`` / ``'mean'``, both stress updates and
  bulk-viscosity forms, ``erosion`` ``'any'`` / ``'all'``), the time step on the current
  geometry; the same materials as Hex8R (point-solid kernel ``csrc/fex_solid_pt.h``).
* Hyperelastic materials (Hex8R and the point solids, not TShell8), with the deformation
  gradient of the torch block and the time step on the effective tangent
  (``wave_modulus_points``):
  :class:`~crashproof.explicit.hyperelastic.PolynomialHyperelastic` with any terms `C_{ij}`
  and `D_i` (Neo-Hooke, Mooney-Rivlin, full and reduced polynomial, Yeoh; at most
  ``MAXHT = 10`` terms and ``MAXHD = 6`` `D_i`),
  :class:`~crashproof.explicit.hyperelastic.OgdenHyperelastic` (both ``volumetric`` forms, at
  most ``MAXHT`` pairs; principal stretches by Jacobi rotations in the kernel, ``eigh`` in
  torch), :class:`~crashproof.explicit.hyperelastic.ArrudaBoyceHyperelastic`; each alone, in
  a :class:`~crashproof.explicit.hyperelastic.Viscoelastic` (finite-strain Prony series, both
  ``moduli`` and ``dissipation_form`` options, at most ``MAXPRONY = 10`` terms) or in a
  :class:`~crashproof.explicit.hyperelastic.Mullins`. Also the linear Prony series
  (:class:`~crashproof.explicit.hyperelastic.Viscoelastic` on
  :class:`~crashproof.explicit.hex8r.ElasticSolid`, its tensor state rotated with the
  Jaumann update) on all the solid blocks above including TShell8.
* Materials of all the solid blocks above: also
  :class:`~crashproof.explicit.solid_materials.J2JohnsonCookSolid` with ``thermal``
  (:class:`~crashproof.explicit.plane_stress.AdiabaticHeating`: adiabatic heating, thermal
  softening of the hardening), and a :class:`~crashproof.explicit.failure.FailureMaterial`
  around a J2 solid with one :class:`~crashproof.explicit.ductile.DuctileDamage` criterion (one
  to three mechanisms: :class:`~crashproof.explicit.ductile.DuctileInitiation`,
  :class:`~crashproof.explicit.ductile.ShearInitiation`,
  :class:`~crashproof.explicit.ductile.JohnsonCookInitiation`, each with or without a
  :class:`~crashproof.explicit.ductile.DamageEvolution`; maximum or multiplicative
  combination, ``dmax``, viscosity, ``delete``), with the element length the torch block
  passes (``charlen_source``, ``charlen_current``), ``npts`` 1 or the points of the element,
  the energy split into ``edis`` and ``edmd`` (``ALLDMD``) and heating by the plastic part.
* FailureMaterials around these J2 solids with 1 to ``MAXCRIT = 6`` criteria in any order
  (at most one DuctileDamage): :class:`~crashproof.explicit.failure.JohnsonCookFailure` (rate
  term, ``epsf_min``, ``ifail_so`` 1, 2, 3, the temperature term ``d5`` with a thermal
  material), :class:`~crashproof.explicit.failure.TabulatedFailure` (curves per strain rate,
  ``yscale``, ``rate_scale``, ``dn``, ``dcrit``, the element-size function with
  ``size_scale``, ``el_ref`` and the triaxiality band, fading with ``ecrit``, ``dd``,
  ``fade_exp``, ``ifail_so``), :class:`~crashproof.explicit.failure.BiquadFailure` (``sflag``
  1 and 2, ``mflag``, the size function ``reg_fn``, softening ``icoup = 1`` with ``dcrit``
  and ``exp``) and :class:`~crashproof.explicit.failure.CockcroftLathamFailure` (``c0`` of
  either sign, ``alpha``): the stress of failed points by the largest ``ifail_so``, the product
  of the softening scales, deletion by the criteria with ``ifail_so = 1`` and the material's
  own flag, at ``npts`` 1 or the points of the element. The shell parameters of the criteria
  (``ifail_sh``, ``pthk``, ``p_thick``) do not act on solids, as in torch. Parameters and
  tables of the criteria are in the ``tab`` array of the block.
* On Hex8R, Hex8RAxes and Tet4 (``pressure = 'element'``):
  :class:`~crashproof.explicit.foam.TabulatedFoam` (every ``iflag``, unloading curves, rate
  curves and their filter, ``strain`` ``'small'`` and ``'log'``) and
  :class:`~crashproof.explicit.foam.Honeycomb` (curves of any subset of the directions, every
  abscissa ``iflag``, failure strains, ``small_strain``, the axes bound by Hex8RAxes): separate
  template instances of the element kernels (``csrc/fex_solid_foam.h``), so the kernels of the
  other materials do not change. Settings, curves and axes are in the ``tab`` array of the block.
* :class:`~crashproof.explicit.cohesive.Cohesive8` (exactly) with
  :class:`~crashproof.explicit.cohesive.BilinearTractionSeparation` (QUADS initiation, BK or
  power-law mixed mode): damage, ``ndel``, ``area`` ``'current'`` / ``'initial'``,
  ``frame_terms``, the energies ``eint`` and ``ese`` (``edis = eint - ese``, ``ALLDMD``), the
  time step on the current geometry with the model masses.

Not supported (the blocks stay in torch, :func:`fuse_model` reports them):
:class:`~crashproof.explicit.failure.FLDFailure` (a shell criterion; its torch ``evaluate``
raises on solids), more than one DuctileDamage or more than ``MAXCRIT`` criteria in a
FailureMaterial, a FailureMaterial around a material other than the J2 solids (e.g. a
hyperelastic or viscoelastic one, a foam), foams and honeycombs on the other solid blocks, other
solid materials, hyperelastic materials with more terms than the limits above,
any hyperelastic material on TShell8, materials or hardening laws with attributes
the compiled path does not know (e.g. options added later), other traction-separation laws.

Notes
-----
The compiled kernels are line-by-line ports of the torch blocks, with the operations in the
same order; the remaining differences are the order of the sums inside torch ``einsum``/``bmm``
and the solve of the Jaumann rotation increment (LU in torch, the adjugate here), which give
differences of order `10^{-16}` per increment; for Tet10M also the 4 x 4 inverse and solve
of its projection (LU in torch, Gauss-Jordan here), for the shear criterion of the ductile
damage and the Cockcroft-Latham criterion the principal stresses (``eigvalsh`` in torch,
Jacobi rotations here), for Ogden the
eigenvalues and eigenvectors of `\boldsymbol b` (``eigh`` in torch, Jacobi rotations here)
and for the finite-strain Prony series the inverse of `\bar{\boldsymbol F}` (LU in torch,
the adjugate here); powers follow the special cases of ``torch.pow`` (exponents 0, 1, 2, 3,
1/2, -1/2, -1, -2), ``pow`` otherwise (torch's vectorised CPU ``pow`` may differ in the last
bit). Close to `\boldsymbol F = \boldsymbol 1` the Ogden stress is formed from the
differences of nearly equal stretches, so there the round-off of the eigenvalues (both
solvers) is amplified by the inverse of the strain (relative `10^{-16}/\varepsilon`). The nodal
pressure of Tet4 is summed at each node from zero in the order of ``index_add_``. The torch
block reassigns its state attributes
at every increment; the compiled block updates the same tensors in place (``sig``,
``sig_loc``, ``sv``, ``hgs``, ``eint``, ``ehg``, ``evd``, ``edis``, ``V``, ``active`` of
Hex8R, and ``failed_pts`` of TShell8 and the point solids (with ``_dp``), ``edmd`` of Hex8R
and the point solids, ``_q_old`` with ``bv_energy = 'trapezoid'``; ``delta``, ``trac``,
``kappa``, ``D``, ``failed``, ``active``, ``eint``, ``ese`` and
``S`` of Cohesive8), so states can be read and compared in the same way.

The extension is compiled on first use (:mod:`crashproof.ext_build`) and cached in
``$FEX_BUILD_DIR/solid_cpu`` or ``solid_cuda`` (default ``~/.cache/crashproof_build``);
``TORCH_CUDA_ARCH_LIST`` defaults to ``8.0`` and ``FEX_NOFMAD`` adds ``-fmad=false``, as in
:mod:`crashproof.explicit.fused_shell`.

References
----------
The formulations are those of the torch blocks and materials; see
:class:`~crashproof.explicit.hex8r.Hex8R`, :class:`~crashproof.explicit.tetpenta.Tet4`,
:class:`~crashproof.explicit.tetpenta.Tet10M`, :class:`~crashproof.explicit.tetpenta.Penta6`,
:class:`~crashproof.explicit.cohesive.Cohesive8`,
:class:`~crashproof.explicit.cohesive.BilinearTractionSeparation`,
:class:`~crashproof.explicit.plane_stress.AdiabaticHeating` and
:class:`~crashproof.explicit.ductile.DuctileDamage` for the references.
"""
import math

import numpy as np
import torch

from ..ext_build import load_ext
from .cohesive import BilinearTractionSeparation, Cohesive8
from .foam import CurveTable, Hex8RAxes, Honeycomb, TabulatedFoam
from .hex8r import ElasticSolid, Hex8R
from .tshell import TShell8
from .c3d10m import C3D10M
from .tetpenta import Tet4, Tet10M, Penta6, _tet10_tables
from .plane_stress import JohnsonCookHardening, AdiabaticHeating
from .solid_materials import J2JohnsonCookSolid
from .tabulated import TabulatedHardening, TabulatedJ2Solid
from .failure import (FailureMaterial, JohnsonCookFailure, TabulatedFailure, BiquadFailure,
                      CockcroftLathamFailure, FLDFailure)
from .hyperelastic import (PolynomialHyperelastic, OgdenHyperelastic, ArrudaBoyceHyperelastic, Viscoelastic,
                           Mullins)
from .ductile import (DuctileDamage, DuctileInitiation, ShearInitiation, JohnsonCookInitiation,
                      DamageEvolution)

__all__ = ['FusedHex8R', 'FusedHex8RAxes', 'FusedCohesive8', 'FusedTShell8', 'FusedTet4', 'FusedTet10M', 'FusedC3D10M',
           'FusedPenta6', 'fuse_solids', 'supported', 'why_not']

MAXRATE = 16       # curves of a tabulated hardening (csrc/fex_solid.h)
MAXNT = 9          # points through the thickness of TShell8
MAXSVS = 120       # state variables per point (csrc/fex_solid.h)
MAXMECH = 3        # mechanisms of a DuctileDamage criterion
MAXCRIT = 6        # criteria of a FailureMaterial
MAXHT = 10         # terms of a hyperelastic strain energy (C_ij; Ogden mu_i, alpha_i)
MAXHD = 6          # volumetric terms D_i of a hyperelastic material
MAXPRONY = 10      # Prony terms of a Viscoelastic material
NMATX0 = 24 + 16 * MAXMECH + 3   # material extension of the settings vectors (fex_solid_bind.h)
NHYPX = 15 + 5 * MAXHT + 4 * MAXHD + 7 * MAXPRONY   # then the hyperelastic materials, Prony, Mullins
NFAILX = 3 + 4 * MAXCRIT   # then the entries of the failure criteria of a FailureMaterial
NMATX = NMATX0 + NHYPX + NFAILX

# attributes of the material and hardening classes that the compiled path reproduces; an
# object with any other attribute (an option added later) stays in torch
# (``abaqus_name`` is a label set by the Abaqus reader; ``nsv``, ``temperature_index`` and
# ``_heat`` come with ``thermal``)
_J2 = {'E', 'nu', 'rho', 'G', 'K', 'wave_modulus', 'h', 'pressure', 'rm', 'tol', 'maxit', 'thermal', 'nsv',
       'temperature_index', '_heat', 'abaqus_name'}
_KNOWN = {
    ElasticSolid: {'E', 'nu', 'rho', 'G', 'K', 'lam', 'wave_modulus', 'abaqus_name'},
    J2JohnsonCookSolid: _J2,
    TabulatedJ2Solid: _J2,
    TabulatedFoam: {'rho', 'nu', 'load', 'unload', 'iflag', 'shape', 'hys', 'fcut', 'strain', 'E0', 'Emax', 'eps_ref',
                    'a', 'y_ref', '_static', 'wave_modulus', 'G', 'abaqus_name'},
    Honeycomb: {'rho', 'strain', 'mod', 'curves', 'iflag', 'scale', 'eps_max', 'axes', 'small_strain',
                'wave_modulus', 'G', 'nu', 'A', 'abaqus_name'},
    AdiabaticHeating: {'t0', 'eta', 'cp', 'rho_cp'},
    FailureMaterial: {'material', 'charlen_current', 'criteria', 'npts', 'k0', 'plane', 'charlen_source', 'ns',
                      'w', 'p_thick_fail', 'softening', '_split', 'i_eps', 'i_lc', 'i_sig', 'i_crit', 'nsv',
                      'plastic_strain_index', 'last_dmd', 'damage_index', 'erosion', '_abaqus_ductile',
                      'abaqus_name'},
    DuctileDamage: {'mech', 'dmax', 'combination', 'viscosity', 'delete', 'nsv', 'i_D', 'i_W', 'ifail_so',
                    'pthk', 'one_left'},
    DuctileInitiation: {'rates', 'curves', '_dev'},
    ShearInitiation: {'rates', 'curves', '_dev', 'ks'},
    JohnsonCookInitiation: {'d', 't_melt', 't_ref', 'eps_dot0'},
    DamageEvolution: {'kind', 'value', 'softening', 'alpha'},
    # OpenRadioss criteria (ifail_sh, pthk, p_thick: shell deletion rule, not used by solids)
    JohnsonCookFailure: {'d', 'eps_dot0', 'ifail_sh', 'ifail_so', 'epsf_min', 'pthk', 'd5', 't_melt', 't_ref'},
    TabulatedFailure: {'curves', 'rates', 'yscale', 'rate_scale', 'dcrit', 'dd', 'dn', 'ifail_sh', 'ifail_so',
                       'pthk', 'size_fn', 'size_scale', 'el_ref', 'shear_limit', 'biax_limit', 'ecrit', 'fade_exp',
                       'nsv'},
    BiquadFailure: {'c', 'x1', 'x2', 'sflag', 'pthk', 'reg_fn', 'el_ref', 'dcrit', 'exp', 'icoup'},
    CockcroftLathamFailure: {'c0', 'alpha'},
    PolynomialHyperelastic: {'C', 'rho', 'form', 'compressibility_default', 'G', 'K', 'lam', 'nu', 'E',
                             'wave_modulus', 'D', 'abaqus_name'},
    OgdenHyperelastic: {'mu', 'alpha', 'volumetric', 'rho', 'form', 'compressibility_default', 'G', 'K', 'lam',
                        'nu', 'E', 'wave_modulus', 'D', 'abaqus_name'},
    ArrudaBoyceHyperelastic: {'mu', 'lam_m', '_k', 'Dab', 'rho', 'form', 'compressibility_default', 'G', 'K',
                              'lam', 'nu', 'E', 'wave_modulus', 'D', 'abaqus_name'},
    Viscoelastic: {'base', 'g', 'k', 'tau', 'moduli', 'dissipation_form', 'uses_F', 'rho', 'G', 'K', 'nu', 'E',
                   'wave_modulus', 'nsv', 'sv_tensors', 'abaqus_name'},
    Mullins: {'base', 'r', 'm', 'beta', 'uses_F', 'rho', 'G', 'K', 'nu', 'E', 'wave_modulus', 'abaqus_name'},
    # m, t_melt, t_ref act only through the material's ``thermal`` (checked in _material_reason)
    JohnsonCookHardening: {'a', 'b', 'n', 'eps_max', 'sig_max', 'c', 'eps_dot0', 'icc', 'vp', 'fcut',
                           'm', 't_melt', 't_ref'},
    TabulatedHardening: {'curves', 'rates', 'scales', 'nrate', 'eps_max', 'fcut', 'vp', 'log_interp', 'a',
                         'c', '_fac', '_dev', '_xs', '_ys', '_r'},
    BilinearTractionSeparation: {'EN', 'ES', 'TN', 'TS', 'GIC', 'GIIC', 'mixed', 'eta', 'alpha', 'd0n',
                                 'd0s'},
}


def _ext(device):
    r"""Compiled extension module (classes ``HexBlock``, ``CohBlock``, ``TshBlock``, ``TetBlock``,
    ``PtBlock``) for a device type, built on first
    use (:func:`crashproof.ext_build.load_ext`)

    Parameters
    ----------
    device : torch.device
        ``'cuda'`` selects the CUDA module, anything else the CPU one.

    Returns
    -------
    module
    """
    return load_ext('solid_' + ('cuda' if device.type == 'cuda' else 'cpu'))


def _unknown(obj):
    r"""Attributes of ``obj`` that the compiled path does not know (empty set: all known)"""
    return set(vars(obj)) - _KNOWN[type(obj)]


def _failure_reason(fm, ng):
    r"""Reason why the :class:`~crashproof.explicit.failure.FailureMaterial` ``fm`` on a block
    with ``ng`` points per element has no compiled version, ``''`` if it has"""
    if _unknown(fm):
        return 'FailureMaterial with attributes unknown to the compiled path: %s' % ', '.join(sorted(_unknown(fm)))
    if fm.plane:
        return 'FailureMaterial on a plane-stress material'
    r = _material_reason(fm.material)
    if r:
        return 'FailureMaterial on a ' + r
    if type(fm.material) is ElasticSolid:
        return 'FailureMaterial on ElasticSolid'
    if type(fm.material) not in (J2JohnsonCookSolid, TabulatedJ2Solid):
        return 'FailureMaterial on %s (the compiled path wraps J2 solids only)' % type(fm.material).__name__
    crit = fm.criteria
    if not 1 <= len(crit) <= MAXCRIT:
        return 'FailureMaterial with %d criteria (the compiled path takes 1 to %d)' % (len(crit), MAXCRIT)
    if sum(type(c) is DuctileDamage for c in crit) > 1:
        return ('FailureMaterial with more than one DuctileDamage criterion (the compiled path has the settings '
                'of one; torch splits the energy with the first only)')
    for c in crit:
        r = _criterion_reason(fm, c)
        if r:
            return r
    if max(getattr(c, 'ifail_so', 1) for c in crit) not in (1, 2, 3):
        return 'FailureMaterial with ifail_so other than 1, 2 or 3'
    if fm.npts not in (1, ng):
        return 'FailureMaterial with npts = %d on a block with %d points per element' % (fm.npts, ng)
    if fm.nsv > MAXSVS:
        return 'more than %d state variables' % MAXSVS
    if fm.k0 < 2:
        return 'FailureMaterial on a material without a strain-rate state variable'
    return ''


def _criterion_reason(fm, c):
    r"""Reason why the criterion ``c`` of the 3D FailureMaterial ``fm`` has no compiled
    version, ``''`` if it has"""
    t = type(c)
    if t is FLDFailure:
        return 'FLDFailure is a shell criterion (its evaluate raises NotImplementedError on solids)'
    if t not in _KNOWN or t is FailureMaterial:
        return 'failure criterion %s has no compiled version' % t.__name__
    if _unknown(c):
        return '%s with attributes unknown to the compiled path: %s' % (t.__name__, ', '.join(sorted(_unknown(c))))
    if t is DuctileDamage:
        if not 1 <= len(c.mech) <= MAXMECH:
            return 'DuctileDamage with more than %d mechanisms' % MAXMECH
        for ini, evo in c.mech:
            if type(ini) not in (DuctileInitiation, ShearInitiation, JohnsonCookInitiation) or _unknown(ini):
                return 'damage initiation %s has no compiled version' % type(ini).__name__
            if evo is not None and (type(evo) is not DamageEvolution or _unknown(evo)):
                return 'damage evolution %s has no compiled version' % type(evo).__name__
    if t is JohnsonCookFailure and c.d5 and getattr(fm.material, 'temperature_index', None) is None:
        return 'JohnsonCookFailure with d5 on a material without a temperature (torch raises)'
    if t is TabulatedFailure and c.nsv not in (1, 3):
        return 'TabulatedFailure with %d state variables' % c.nsv
    return ''


_HYPER = (PolynomialHyperelastic, OgdenHyperelastic, ArrudaBoyceHyperelastic)
_FOAM = (TabulatedFoam, Honeycomb)


def _hyper_base_reason(mat):
    r"""Reason why the hyperelastic material ``mat`` (a base of :data:`_HYPER`) has no compiled
    version, ``''`` if it has"""
    if _unknown(mat):
        return 'hyperelastic material with attributes unknown to the compiled path: %s' % ', '.join(
            sorted(_unknown(mat)))
    nt = {PolynomialHyperelastic: lambda: len(mat.C), OgdenHyperelastic: lambda: len(mat.mu),
          ArrudaBoyceHyperelastic: lambda: len(mat._k)}[type(mat)]()
    if nt > MAXHT:
        return 'hyperelastic material %s with %d terms: at most %d compile (MAXHT)' % (mat.form, nt, MAXHT)
    if len(mat.D) > MAXHD:
        return 'hyperelastic material %s with %d volumetric terms D_i: at most %d compile (MAXHD)' % (
            mat.form, len(mat.D), MAXHD)
    return ''


def _hyper_reason(mat):
    r"""Reason why the hyperelastic material, Viscoelastic or Mullins ``mat`` has no compiled
    version, ``''`` if it has"""
    t = type(mat)
    if t in _HYPER:
        return _hyper_base_reason(mat)
    if _unknown(mat):
        return '%s with attributes unknown to the compiled path: %s' % (t.__name__, ', '.join(sorted(_unknown(mat))))
    base = mat.base
    if t is Viscoelastic and len(mat.tau) > MAXPRONY:
        return 'Viscoelastic with %d Prony terms: at most %d compile (MAXPRONY)' % (len(mat.tau), MAXPRONY)
    if t is Viscoelastic and not mat.uses_F:
        if type(base) is not ElasticSolid or _unknown(base):
            return 'Viscoelastic on %s has no compiled version' % type(base).__name__
        return ''
    if type(base) not in _HYPER:
        return '%s on %s has no compiled version' % (t.__name__, type(base).__name__)
    return _hyper_base_reason(base)


def _material_reason(mat, ng=1, foam=False):
    r"""Reason why the solid material ``mat`` (on a block with ``ng`` points per element) has no
    compiled version, ``''`` if it has; ``foam``: the block compiles foams and honeycombs"""
    if type(mat) in _FOAM:
        return _foam_reason(mat) if foam else 'material %s is compiled on Hex8R and Tet4 (pressure=\'element\') only' \
            % type(mat).__name__
    if type(mat) is FailureMaterial:
        if type(mat.material) in _HYPER + (Viscoelastic, Mullins):
            return 'FailureMaterial on %s has no compiled version' % type(mat.material).__name__
        return _failure_reason(mat, ng)
    if type(mat) in _HYPER + (Viscoelastic, Mullins):
        return _hyper_reason(mat)
    if type(mat) not in (ElasticSolid, J2JohnsonCookSolid, TabulatedJ2Solid):
        return 'material %s has no compiled version' % type(mat).__name__
    th = getattr(mat, 'thermal', None)
    if th is not None and (type(th) is not AdiabaticHeating or _unknown(th)):
        return 'material %s with heating %s has no compiled version' % (type(mat).__name__, type(th).__name__)
    if _unknown(mat):
        return 'material %s with attributes unknown to the compiled path: %s' % (
            type(mat).__name__, ', '.join(sorted(_unknown(mat))))
    if type(mat) is ElasticSolid:
        return ''
    h = mat.h
    if type(h) not in (JohnsonCookHardening, TabulatedHardening):
        return 'hardening %s has no compiled version' % type(h).__name__
    if _unknown(h):
        return 'hardening %s with attributes unknown to the compiled path: %s' % (
            type(h).__name__, ', '.join(sorted(_unknown(h))))
    if type(h) is TabulatedHardening:
        if h.nrate > MAXRATE:
            return 'more than %d yield curves' % MAXRATE
        if h._fac is not None:
            return 'tabulated hardening with a damage factor'
    return ''


def _bv_reason(block):
    r"""Reason why the bulk viscosity energy booking of a solid block has no compiled version"""
    if block.bv_energy not in ('end', 'trapezoid'):
        return 'bv_energy = %r has no compiled version' % (block.bv_energy,)
    return ''


def _bvf(block):
    r"""Kernel flag of the bulk viscosity: 0 ``'radioss'``, 1 ``'abaqus'``, + 2 for
    ``bv_energy = 'trapezoid'``"""
    return (0 if block.bv_form == 'radioss' else 1) + (2 if block.bv_energy == 'trapezoid' else 0)


def _evd_buffer(block):
    r"""The ``evd`` array of the kernels: ``block.evd`` (ne,), or with ``bv_energy = 'trapezoid'``
    a (2, ne) tensor whose rows become ``block.evd`` and ``block._q_old`` (the viscous pressure
    `q^n`; ``bv_work`` in ``csrc/fex_solid.h``)"""
    if block.bv_energy == 'end':
        return block.evd
    b = torch.stack((block.evd, block._q_old)).contiguous()
    block.evd, block._q_old = b[0], b[1]
    return b


def why_not(block):
    r"""Reason why ``block`` has no compiled version, ``''`` if it has one

    Parameters
    ----------
    block : object
        Element block of a :class:`~crashproof.explicit.model.CrashModel`.

    Returns
    -------
    str
        The reason.
    """
    t = type(block)
    if t in (Hex8R, FusedHex8R, Hex8RAxes, FusedHex8RAxes):
        return _bv_reason(block) or _material_reason(block.material, foam=True)
    if t in (TShell8, FusedTShell8):
        if getattr(block.material, 'uses_F', False):
            return 'TShell8 takes no hyperelastic material'
        return _bv_reason(block) or _material_reason(block.material, block.N)
    if t in (Tet4, FusedTet4, Tet10M, FusedTet10M, C3D10M, FusedC3D10M, Penta6, FusedPenta6):
        return _bv_reason(block) or _material_reason(block.material, block.ng,
                                                     t in (Tet4, FusedTet4) and block.pressure == 'element')
    if t in (Cohesive8, FusedCohesive8):
        m = block.material
        if type(m) is not BilinearTractionSeparation:
            return 'traction-separation law %s has no compiled version' % type(m).__name__
        if _unknown(m):
            return 'law with attributes unknown to the compiled path: %s' % ', '.join(sorted(_unknown(m)))
        return ''
    return 'block %s has no compiled solid version' % t.__name__


def supported(block):
    r"""Whether a solid block has a compiled version

    The block is one of the following, or the compiled class of one of them (exact types, no other
    subclass), with a material of the list in the module documentation:

    * :class:`~crashproof.explicit.hex8r.Hex8R` and :class:`~crashproof.explicit.foam.Hex8RAxes`;
    * :class:`~crashproof.explicit.tshell.TShell8` (no hyperelastic material);
    * :class:`~crashproof.explicit.tetpenta.Tet4`, :class:`~crashproof.explicit.tetpenta.Tet10M` and
      :class:`~crashproof.explicit.tetpenta.Penta6`;
    * :class:`~crashproof.explicit.cohesive.Cohesive8` with a
      :class:`~crashproof.explicit.cohesive.BilinearTractionSeparation`.

    Foams and honeycombs are compiled on Hex8R, Hex8RAxes and Tet4 with ``pressure = 'element'`` only.
    :func:`why_not` gives the reason of a ``False``.

    Parameters
    ----------
    block : object
        Element block of a :class:`~crashproof.explicit.model.CrashModel`.

    Returns
    -------
    bool
        ``True`` if the block has a compiled version.
    """
    return why_not(block) == ''


def _csr(conn, dev):
    r"""Connectivity, block nodes and the CSR lists of the rows ``nen e + a`` of each node,
    increasing"""
    nen = np.asarray(conn).shape[-1]
    conn = np.asarray(conn).reshape(-1)
    order = np.argsort(conn, kind='stable')
    nodes, counts = np.unique(conn, return_counts=True)
    nptr = np.concatenate(([0], np.cumsum(counts)))
    i32 = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.int32, device=dev)
    return [i32(conn.reshape(-1, nen)), i32(nodes), i32(nptr), i32(order)]


def _opt(block, name, dev):
    r"""Contiguous float64 copy of the optional set-up tensor ``block.name`` (hyperelastic
    materials: ``_b0V`` of Hex8R, ``_gradX`` of the point solids), empty if absent"""
    t = getattr(block, name, None)
    if t is None:
        return torch.zeros(0, dtype=torch.float64, device=dev)
    return t.to(dtype=torch.float64, device=dev).contiguous()


def _hardening_alpha(h, dt):
    r"""Strain-rate filter coefficient of the hardening ``h`` for a device increment ``dt``
    (``h.alpha`` on the device)"""
    if type(h) is TabulatedHardening:
        off = h.nrate == 1 or math.isinf(h.fcut)
    else:
        off = h.c == 0. or math.isinf(h.fcut)
    if off:
        return torch.ones_like(dt)
    return torch.clamp(2. * math.pi * h.fcut * dt, max=1.)


def _alpha_of(mat, dt):
    r"""Strain-rate filter coefficient of the material ``mat`` for the increment ``dt`` (float)"""
    if type(mat) is TabulatedFoam:
        return min(1., 2. * math.pi * mat.fcut * dt) if mat.fcut > 0. else 1.
    h = getattr(mat, 'h', None)
    return 1. if h is None else h.alpha(dt)


def _alpha_dev(mat, dt):
    r""":func:`_alpha_of` for a device increment ``dt``, on the device"""
    if type(mat) is TabulatedFoam and mat.fcut > 0.:
        return torch.clamp(2. * math.pi * mat.fcut * dt, max=1.)
    h = getattr(mat, 'h', None)
    return torch.ones_like(dt) if h is None else _hardening_alpha(h, dt)


def _base(mat):
    r"""The point material of ``mat`` (the wrapped one of a FailureMaterial)"""
    return mat.material if type(mat) is FailureMaterial else mat


def _ductile(fm):
    r"""Index of the DuctileDamage criterion of the FailureMaterial ``fm``, ``None`` if none"""
    k = [i for i, c in enumerate(fm.criteria) if type(c) is DuctileDamage]
    return k[0] if k else None


def _tab_buffer(mat, dev):
    r"""Curves of a tabulated hardening as one array (the values of
    ``TabulatedHardening._setup``), followed (FailureMaterial) by the tables of the damage
    initiation criteria of a DuctileDamage (offsets in ``_damage_tables``) and the parameters
    and tables of the other criteria (``_crit_tables``), and the number of curves, rates and
    offsets of the settings vector (layout in ``csrc/fex_solid.h``, ``SolidMat``), then the
    offsets of the ductile tables and of the criteria"""
    tab, extra = _hardening_buffer(_base(mat), dev)
    if type(mat) is FailureMaterial:
        kd = _ductile(mat)
        vals, offs = _damage_tables(mat.criteria[kd], tab.numel()) if kd is not None else ([], [])
        cv, coffs = _crit_tables(mat, tab.numel() + len(vals))
        vals = vals + cv
        if vals:
            tab = torch.cat((tab, torch.tensor(vals, dtype=torch.float64, device=dev))).contiguous()
        extra = extra + (offs, coffs)
    return tab, extra


def _curve(c):
    r"""A curve (x, y) of a criterion as the list m, xs (m), ys (m)"""
    x, y = (torch.as_tensor(v).double().cpu().reshape(-1).tolist() for v in c)
    return [float(len(x))] + [float(v) for v in x] + [float(v) for v in y]


def _crit_tables(fm, start):
    r"""Parameters and tables of the OpenRadioss criteria of the FailureMaterial ``fm`` as a
    list (layout per criterion above ``tpow`` in ``csrc/fex_solid.h``) and the offset of each
    criterion from ``start`` (0 for a DuctileDamage)"""
    vals, offs = [], []
    for c in fm.criteria:
        t = type(c)
        offs.append(start + len(vals) if t is not DuctileDamage else 0)
        if t is JohnsonCookFailure:
            vals += list(c.d) + [c.eps_dot0, c.epsf_min, c.d5, c.t_melt if c.d5 else 0., c.t_ref]
        elif t is TabulatedFailure:
            vals += [len(c.curves), c.yscale, c.rate_scale, c.dcrit, c.dd, c.dn, 1 if c.nsv == 3 else 0, c.ecrit,
                     c.fade_exp, 0 if c.size_fn is None else 1, c.size_scale, c.el_ref, c.shear_limit,
                     c.biax_limit]
            vals += [float(r) for r in c.rates]
            for cu in c.curves:
                vals += _curve(cu)
            if c.size_fn is not None:
                vals += _curve(c.size_fn)
        elif t is BiquadFailure:
            # the constants of BiquadFailure.failure_strain, computed as there
            a0, a1, a2 = (float(x) for x in c.x1)
            b0, b1, b2 = (float(x) for x in c.x2)
            s1x = 1. / math.sqrt(3.)
            s1y = b0 + b1 * s1x + b2 * s1x ** 2
            p1x, p2x = 1. / 3., 2. / 3.
            p1y = a0 + a1 * p1x + a2 * p1x ** 2
            p2y = b0 + b1 * p2x + b2 * p2x ** 2
            ka = (p1y - s1y) / (p1x - s1x) ** 2
            kb = (p2y - s1y) / (p2x - s1x) ** 2
            vals += [a0, a1, a2, b0, b1, b2, c.sflag, s1x, s1y, ka, kb, c.icoup, c.dcrit, c.exp,
                     0 if c.reg_fn is None else 1, c.el_ref]
            if c.reg_fn is not None:
                vals += _curve(c.reg_fn)
        elif t is CockcroftLathamFailure:
            vals += [c.c0, c.alpha]
        elif t is FLDFailure:     # shells only (csrc/fex_shell_fm.h)
            vals += [c.ifail_sh] + _curve((c.x, c.y))
    return [float(v) for v in vals], offs


def _damage_tables(c, start):
    r"""Tables of the tabulated initiation criteria of the DuctileDamage ``c`` as a list (for
    each: number of rates, rates, then per rate the number of points, abscissae, values) and
    their offsets from ``start``"""
    vals, offs = [], []
    for ini, evo in c.mech:
        offs.append(start + len(vals))
        if type(ini) in (DuctileInitiation, ShearInitiation):
            vals += [float(len(ini.rates))] + [float(r) for r in ini.rates]
            for x, y in ini.curves:
                vals += [float(len(x))] + [float(v) for v in x] + [float(v) for v in y]
    return vals, offs


def _hardening_buffer(mat, dev):
    r"""Curves of a tabulated hardening of ``mat`` (see :func:`_tab_buffer`)"""
    h = getattr(mat, 'h', None)
    rates, off = [0.] * MAXRATE, [0] * (MAXRATE + 1)
    if type(mat) in _FOAM:
        return torch.tensor(_foam_buffer(mat), dtype=torch.float64, device=dev), (0, rates, off)
    if not isinstance(h, TabulatedHardening):
        return torch.zeros(0, dtype=torch.float64, device=dev), (0, rates, off)
    h._setup(dev)
    parts, o = [], 0
    for k, (x, y) in enumerate(zip(h._xs, h._ys)):
        off[k] = o
        parts += [x, y]
        o += 2 * x.numel()
    for k in range(h.nrate, MAXRATE + 1):
        off[k] = o
    rates[:h.nrate] = [float(r) for r in h.rates]
    return torch.cat(parts).contiguous(), (h.nrate, rates, off)


def _foam_buffer(m):
    r"""Settings and curves of a :class:`TabulatedFoam` or :class:`Honeycomb` (after ``bind``) as one list,
    the ``tab`` array of the block (layout in ``csrc/fex_solid_foam.h``)"""
    def add(p, c):   # offset of a CurveTable appended to p, -1 without one
        if c is None:
            return -1
        o, y = len(p), c.y
        p += [y.shape[0], y.shape[1]] + c.x.tolist() + (c.r.tolist() if c.r is not None else [0.] * y.shape[0]) \
            + y.reshape(-1).tolist()
        return o
    if type(m) is TabulatedFoam:
        p = [m.iflag, m.shape, m.hys, m.fcut, 1 if m.strain == 'small' else 0, m.E0, m.Emax, m.eps_ref, m.a, m.y_ref,
             m.nu, 0, 0, 0]
        p[11], p[12], p[13] = add(p, m.load), add(p, m.unload), add(p, m._static)
        return [float(v) for v in p]
    p = m.mod + m.scale + m.eps_max + list(m.iflag) + [1 if m.small_strain else 0, 1 if m.strain == 'small' else 0] \
        + [0] * 7
    for i, c in enumerate(m.curves):
        p[22 + i] = add(p, c)
    p[28] = -1 if m.A is None else len(p)
    if m.A is not None:
        p += m.A.reshape(-1).tolist()
    return [float(v) for v in p]


def _foam_reason(m):
    r"""Reason why a foam or honeycomb has no compiled version, ``''`` if it has"""
    if _unknown(m):
        return 'material %s with attributes unknown to the compiled path: %s' % (
            type(m).__name__, ', '.join(sorted(_unknown(m))))
    for c in ([m.load, m.unload] if type(m) is TabulatedFoam else m.curves):
        if c is not None and type(c) is not CurveTable:
            return 'curve %s has no compiled version' % type(c).__name__
    return ''


def _ext_params(m, extra, csrc_ok=('volume',)):
    r"""Material extension of the settings vectors (``NMATX`` entries, layout in
    ``csrc/fex_solid_bind.h``): adiabatic heating, the FailureMaterial (its layout, the
    DuctileDamage settings, then from ``NMATX0 + NHYPX`` the list of criteria: kind, offset of
    the flag, deletion by ``ifail_so = 1``, offset of the parameters in ``tab``);
    ``csrc_ok`` the ``charlen_source`` values for which the block passes a length"""
    x = [0.] * NMATX
    base = _base(m)
    th = getattr(base, 'thermal', None)
    if th is not None:
        h = base.h
        x[0:5] = [1, h.m, h.t_ref, h.t_melt, base._heat]
    if type(m) is FailureMaterial:
        kd = _ductile(m)
        ti = getattr(base, 'temperature_index', None)
        src = getattr(m, 'charlen_source', None)
        csrc = {'volume': 1, 'timestep': 2, 'area': 3}.get(src, 0) if src in csrc_ok else 0
        x[5:17] = [1, m.k0, m.nsv, m.i_eps, m.i_lc, m.i_sig, m.i_crit[kd] if kd is not None else 0,
                   1 if m.charlen_current else 0, m.npts, -1 if ti is None else ti,
                   1 if (kd is not None and ti is not None and hasattr(base, '_heat')) else 0, csrc]
        f = NMATX0 + NHYPX
        crit = m.criteria
        x[f:f + 3] = [len(crit), 1 if m.softening else 0, max(getattr(c, 'ifail_so', 1) for c in crit)]
        kind = {DuctileDamage: 0, JohnsonCookFailure: 1, TabulatedFailure: 2, BiquadFailure: 3,
                CockcroftLathamFailure: 4, FLDFailure: 5}
        for k, c in enumerate(crit):
            x[f + 3 + 4 * k:f + 7 + 4 * k] = [kind[type(c)], m.i_crit[k], 1 if getattr(c, 'ifail_so', 1) == 1 else 0,
                                              extra[4][k]]
    if type(m) is FailureMaterial and _ductile(m) is not None:
        c = m.criteria[_ductile(m)]
        x[17:24] = [len(c.mech), 0 if c.combination == 'maximum' else 1, 1 if c.delete else 0, c.i_D, c.i_W,
                    c.dmax, c.viscosity]
        offs = extra[3]
        for k, (ini, evo) in enumerate(c.mech):
            y = [0.] * 16
            y[0] = {DuctileInitiation: 0, ShearInitiation: 1, JohnsonCookInitiation: 2}[type(ini)]
            y[4] = offs[k]
            if type(ini) is ShearInitiation:
                y[5] = ini.ks
            if type(ini) is JohnsonCookInitiation:
                y[6:11] = list(ini.d)
                y[11:14] = [ini.t_melt, ini.t_ref, ini.eps_dot0]
            if evo is not None:
                y[1:4] = [1, 0 if evo.kind == 'displacement' else 1, 0 if evo.softening == 'linear' else 1]
                y[14:16] = [evo.value, evo.alpha]
            x[24 + 16 * k:40 + 16 * k] = y
    if type(m) is PolynomialHyperelastic:
        k = 24 + 16 * MAXMECH
        x[k:k + 3] = [m.C.get((1, 0), 0.), m.C.get((0, 1), 0.), m.D[0]]
    if type(m) in _HYPER + (Viscoelastic, Mullins):
        x[NMATX0:NMATX0 + NHYPX] = _hyper_params(m)
    return [float(v) for v in x]


def _hyper_params(m):
    r"""The ``NHYPX`` settings of a hyperelastic material, Viscoelastic or Mullins ``m`` (layout
    in ``csrc/fex_solid_bind.h``, MatExt in ``csrc/fex_solid.h``); the coefficients are formed
    as in the torch expressions of :mod:`crashproof.explicit.hyperelastic`"""
    h = [0.] * NHYPX
    t = type(m)
    base = m.base if t in (Viscoelastic, Mullins) else m
    T0, D0, P0 = 15, 15 + 5 * MAXHT, 15 + 5 * MAXHT + 4 * MAXHD
    if type(base) in _HYPER:
        bt = type(base)
        h[0] = _HYPER.index(bt)
        if bt is PolynomialHyperelastic:
            terms = [(i, j, c, 0., 0.) for (i, j), c in base.C.items()]
        elif bt is OgdenHyperelastic:
            terms = [(0, 0, 2. * mu / a, a, 2. * mu / a ** 2) for mu, a in zip(base.mu, base.alpha)]
        else:
            terms = [(i, 0, k, (i + 1) * k, 0.) for i, k in enumerate(base._k)]
        h[2] = len(terms)
        for n, y in enumerate(terms):
            h[T0 + 5 * n:T0 + 5 * n + 5] = list(y)
        if bt is ArrudaBoyceHyperelastic:
            h[3], h[8] = 2, base.Dab
        elif bt is OgdenHyperelastic and base.volumetric == 'log':
            h[3], h[7] = 1, base.K
        else:
            vol = [(i, 2. * i / D, 2. * i * (2 * i - 1) / D, D) for i, D in enumerate(base.D, 1) if D > 0.]
            h[4] = len(vol)
            for n, y in enumerate(vol):
                h[D0 + 4 * n:D0 + 4 * n + 4] = list(y)
    if t is Viscoelastic:
        h[1] = 1 if m.uses_F else 0
        h[5] = len(m.tau)
        h[6] = 0 if m.dissipation_form == 'balance' else 1
        h[9], h[10] = 1. - sum(m.g), 1. - sum(m.k)
        G, K = m.base.G, m.base.K
        for n, (g, k, tau) in enumerate(zip(m.g, m.k, m.tau)):
            h[P0 + 7 * n:P0 + 7 * n + 7] = [tau, g, k, g / (2. * G * tau), k / (K * tau), g / (4. * G),
                                            k / (2. * K)]
    if t is Mullins:
        h[1] = 2
        h[11:15] = [m.r, m.m, m.beta, m.r * math.sqrt(math.pi)]
    return h


def _material_params(m, extra):
    r"""Settings of the solid material ``m`` (entries 15.. of the Hex8R settings vector, layout
    in ``csrc/fex_solid_bind.h``; of the wrapped material of a FailureMaterial); ``extra``
    from :func:`_tab_buffer`"""
    nrate, rates, off = extra[:3]
    m = _base(m)
    if type(m) in _FOAM:   # settings in tab (_foam_buffer); here those the element reads
        return [4 if type(m) is TabulatedFoam else 5, 0., m.nu, m.rho, m.G, 0., 0., m.wave_modulus] + [0.] * 16 \
            + rates + off
    hyper = getattr(m, 'uses_F', False)
    lvisc = type(m) is Viscoelastic and not hyper
    j2 = type(m) not in (ElasticSolid,) + _HYPER + (Viscoelastic, Mullins)
    lam = m.base.lam if type(m) in (Viscoelastic, Mullins) else (m.lam if not j2 else m.K - 2. * m.G / 3.)
    p = [2 if hyper else (3 if lvisc else (1 if j2 else 0)), m.E, m.nu, m.rho, m.G, m.K, lam, m.wave_modulus]
    if j2:
        h = m.h
        tabh = type(h) is TabulatedHardening
        p += [0 if m.pressure == 'radioss' else 1, 0 if m.rm == 'newton' else 1, m.maxit, m.tol, 1 if tabh else 0]
        if tabh:
            p += [h.a, 0., 1., h.eps_max, math.inf, 0., 1., 1, h.vp, nrate, 1 if h.log_interp else 0]
        else:
            p += [h.a, h.b, h.n, h.eps_max, h.sig_max, h.c, h.eps_dot0, h.icc, h.vp, 0, 0]
    else:
        p += [0, 0, 0, 0., 0] + [0.] * 9 + [0, 0]
    return p + rates + off


def _bound(b):
    r"""Last entry of the settings vector: 1 for ``dt_bound = 'element'`` (``csrc/fex_step_bound.h``)"""
    return [1. if b.dt_bound == 'element' else 0.]


class _FusedLoops:
    r"""Choice of the loops of a compiled block and the time steps that the vector loops write with the forces"""
    _dt_of = None

    def _dt_state(self, s):
        r"""What the element time steps depend on: tensors and their versions"""
        return tuple((id(x), x._version) for x in (s.u, s.v, self.active))

    @property
    def isa(self):
        r"""Loops of the block on the CPU: ``'avx512'``, ``'avx2'`` or ``'base'``, vector loops (``csrc/fex_solid_v.h``, ``fex_solid_pt_v.h``,
        ``fex_solid_tsh_v.h``) with the best instruction set of the processor, the same bits for each; ``'scalar'``, one element at a time, the
        instance that CUDA compiles. The vector loops take every setting; elastic points and J2 points with Johnson-Cook or tabulated hardening without failure
        model and heating are vectors there, the others are updated lane by lane. To be set after ``setup``. ``'cuda'`` on the GPU."""
        return getattr(self._blk, 'isa', 'cuda')

    @isa.setter
    def isa(self, name):
        self._blk.isa, self._dt_of = name, None

    def _keep_dt(self, s):
        r"""The vector loops have written the time steps with the forces: they hold for the present state (:meth:`_dt_state`)"""
        self._dt_of = self._dt_state(s) if self.isa not in ('scalar', 'cuda') else None


class FusedHex8R(_FusedLoops, Hex8R):
    r""":class:`~crashproof.explicit.hex8r.Hex8R` with compiled ``forces`` (same parameters)"""

    def setup(self, solver):
        r"""Create the state tensors (torch block ``setup``) and the compiled block on the device
        of ``solver``

        Parameters
        ----------
        solver : CrashSolver
            The solver.

        Raises
        ------
        NotImplementedError
            For an unsupported material or a dtype other than ``torch.float64``.
        """
        r = why_not(self)
        if r:
            raise NotImplementedError('FusedHex8R: ' + r)
        if solver.dtype != torch.float64:
            raise NotImplementedError('the compiled solid block works in float64')
        super().setup(solver)
        self._bind(solver)
        if self.time_step_mode() == 'current':
            self.stable_dt_current = self._stable_dt_compiled

    def _bind(self, solver):
        r"""Create the compiled block on the state tensors of the block (made contiguous)"""
        dev = solver.dev
        for name in ('sig', 'sig_loc', 'sv', 'hgs', 'eint', 'ehg', 'evd', 'edis', 'V', 'active', 'V0', 'J0ci',
                     'E0', 'a0', 'edmd'):
            setattr(self, name, getattr(self, name).contiguous())
        tab, extra = _tab_buffer(self.material, dev)
        self._extra = extra
        self.fe = torch.zeros(self.ne, 8, 3, dtype=torch.float64, device=dev)
        self.dte = torch.full((self.ne,), math.inf, dtype=torch.float64, device=dev)
        evd = _evd_buffer(self)
        self._T = _csr(self.conn, dev) + [self.sig, self.sig_loc, self.sv, self.hgs, self.eint, self.ehg,
                                          evd, self.edis, self.V, self.active, self.V0, self.J0ci,
                                          self.E0, self.a0, tab, self.fe, self.dte, self.edmd,
                                          _opt(self, '_b0V', dev)]
        self._blk = _ext(dev).HexBlock(self._T, self._params(extra))
        self._dt_of = None

    def _stable_dt_compiled(self, solver):
        r"""Element time steps on the current geometry (``time_step = 'current'``), compiled
        (see :meth:`Hex8R._stable_dt_current <crashproof.explicit.hex8r.Hex8R._stable_dt_current>`:
        the same expression, one thread per element, no torch gradient evaluation). The vector loops of the CPU write them
        with the forces: they hold until the positions, the velocities or the active elements change."""
        if self._dt_of is not None and self._dt_of == self._dt_state(solver):
            return self.dte
        self._dt_of = None
        self._blk.dt(solver.X0.contiguous(), solver.u.contiguous(), solver.v.contiguous())
        return self.dte

    def _params(self, extra):
        r"""Settings vector of the compiled block (layout in ``csrc/fex_solid_bind.h``)"""
        p = [self.ne, int(getattr(self.material, 'nsv', 0)),
             {'viscous': 0, 'stiffness': 1, 'physical': 2, 'none': 3, 'abaqus': 4, 'abaqus_stiffness': 5, 'enhanced': 6}[self.hourglass],
             0 if self.stress_update == 'corotational' else 1, 0 if self.gradient == 'fb' else 1,
             _bvf(self), 0 if self.length == 'fb' else 1, 1 if self.icpre else 0,
             self.h, self.hq, self.hs, self.dn, self.b_lin, self.b_quad, self._c]
        p = p + _material_params(self.material, extra)
        p += [0 if self.hg_plastic == 'elastic' else 1, self.hg_min]
        return [float(x) for x in p] + _ext_params(self.material, extra) + _bound(self)

    def _alpha(self, dt):
        return _alpha_of(self.material, dt)

    def forces(self, s, dt):
        r"""Internal forces at the end of the increment, compiled (see
        :meth:`Hex8R.forces <crashproof.explicit.hex8r.Hex8R.forces>`): updates the block state in
        place and adds to ``s.fint``

        Parameters
        ----------
        s : CrashSolver
            The solver.
        dt : float
            Time increment, in the time unit of the model.
        """
        self._blk.forces(s.X0.contiguous(), s.u.contiguous(), s.v.contiguous(), s.fint, float(dt),
                         float(self._alpha(dt)))
        self._keep_dt(s)

    def forces_dev(self, s, dt):
        r""":meth:`forces` with the increment ``dt`` a device scalar (device-time mode of the
        solver; no synchronisation)

        Parameters
        ----------
        s : CrashSolver
            The solver.
        dt : 0-d tensor
            Time increment on the device, in the time unit of the model.
        """
        dtv = torch.stack([dt, _alpha_dev(self.material, dt)], -1)
        self._blk.forces_dev(s.X0.contiguous(), s.u.contiguous(), s.v.contiguous(), s.fint, dtv)
        self._keep_dt(s)


class FusedHex8RAxes(FusedHex8R, Hex8RAxes):
    r""":class:`~crashproof.explicit.foam.Hex8RAxes` with compiled ``forces`` (same parameters): the
    material axes are bound in the torch ``setup``, before the compiled block is made"""


class FusedCohesive8(Cohesive8):
    r""":class:`~crashproof.explicit.cohesive.Cohesive8` with compiled ``forces`` and
    ``stable_dt_current`` (same parameters)"""

    def setup(self, solver):
        r"""Create the state tensors (torch block ``setup``) and the compiled block on the device
        of ``solver``

        Parameters
        ----------
        solver : CrashSolver
            The solver.

        Raises
        ------
        NotImplementedError
            For an unsupported law or a dtype other than ``torch.float64``.
        """
        r = why_not(self)
        if r:
            raise NotImplementedError('FusedCohesive8: ' + r)
        if solver.dtype != torch.float64:
            raise NotImplementedError('the compiled solid block works in float64')
        super().setup(solver)
        self._bind(solver)

    def _bind(self, solver):
        r"""Create the compiled block on the state tensors of the block (made contiguous)"""
        dev, ne = solver.dev, self.ne
        for name in ('dref', 'A0g', '_wa', 'delta', 'trac', 'kappa', 'D', 'failed', 'active', 'eint', 'ese', 'S'):
            setattr(self, name, getattr(self, name).contiguous())
        f64 = dict(dtype=torch.float64, device=dev)
        self.fe = torch.zeros(ne, 8, 3, **f64)
        self._rows = torch.zeros(ne, 8, **f64)
        self.dte = torch.full((ne,), math.inf, **f64)
        self._T = _csr(self.conn, dev) + [self.dref, self.A0g, self._wa, self.delta, self.trac, self.kappa,
                                          self.D, self.eint, self.ese, self.failed, self.active, self.fe,
                                          self._rows, self.S, self.dte, torch.zeros(0, **f64)]
        self._blk = _ext(dev).CohBlock(self._T, self._params())

    def _params(self):
        r"""Settings vector of the compiled block (layout in ``csrc/fex_solid_bind.h``)"""
        m = self.material
        p = [self.ne, 0 if m.mixed == 'bk' else 1, self.ndel, 1 if self.area == 'initial' else 0,
             1 if self.frame_terms else 0, m.EN, m.ES, m.GIC, m.GIIC, m.d0n, m.d0s, m.eta, m.alpha]
        return [float(x) for x in p]

    def forces(self, s, dt):
        r"""Internal forces at the end of the increment, compiled (see
        :meth:`Cohesive8.forces <crashproof.explicit.cohesive.Cohesive8.forces>`): updates the
        block state in place and adds to ``s.fint``

        Parameters
        ----------
        s : CrashSolver
            The solver.
        dt : float
            Time increment, in the time unit of the model.
        """
        X0 = s.X0.contiguous()
        self._blk.forces(X0, s.u.contiguous(), s.fint, X0)

    def forces_dev(self, s, dt):
        r""":meth:`forces` in the device-time mode of the solver (the law does not use ``dt``)

        Parameters
        ----------
        s : CrashSolver
            The solver.
        dt : 0-d tensor
            Time increment on the device, in the time unit of the model.
        """
        self.forces(s, dt)

    def stable_dt_current(self, solver):
        r"""Element time steps `\min_I 2\sqrt{m_I / S_I}` with the nodal masses of the model,
        compiled (see :meth:`Cohesive8.stable_dt_current
        <crashproof.explicit.cohesive.Cohesive8.stable_dt_current>`); updates ``S``

        Parameters
        ----------
        solver : CrashSolver
            The solver.

        Returns
        -------
        (ne,) tensor
            Time steps before the safety factor, in the time unit of the model.
        """
        self._blk.dt(solver.X0.contiguous(), solver.u.contiguous(), solver.mass.contiguous())
        return self.dte


class FusedTShell8(_FusedLoops, TShell8):
    r""":class:`~crashproof.explicit.tshell.TShell8` with compiled ``forces`` and
    ``stable_dt_current`` (same parameters)"""

    def setup(self, solver):
        r"""Create the state tensors (torch block ``setup``) and the compiled block on the device
        of ``solver``

        Parameters
        ----------
        solver : CrashSolver
            The solver.

        Raises
        ------
        NotImplementedError
            For an unsupported material or a dtype other than ``torch.float64``.
        """
        r = why_not(self)
        if r:
            raise NotImplementedError('FusedTShell8: ' + r)
        if solver.dtype != torch.float64:
            raise NotImplementedError('the compiled solid block works in float64')
        super().setup(solver)
        self._bind(solver)

    def _bind(self, solver):
        r"""Create the compiled block on the state tensors of the block (made contiguous)"""
        dev, ne = solver.dev, self.ne
        for name in ('sig', 'sig_loc', 'sv', 'hgs', 'eint', 'ehg', 'evd', 'edis', 'V', 'active', 'failed_pts',
                     'V0', 'J0ci', 'E0', 'a0'):
            setattr(self, name, getattr(self, name).contiguous())
        f64 = dict(dtype=torch.float64, device=dev)
        self.fe = torch.zeros(ne, 8, 3, **f64)
        self.dte = torch.full((ne,), math.inf, **f64)
        tab, extra = _tab_buffer(self.material, dev)
        evd = _evd_buffer(self)
        self._T = _csr(self.conn, dev) + [self.sig, self.sig_loc, self.sv, self.hgs, self.eint, self.ehg,
                                          evd, self.edis, self.V, self.active, self.failed_pts, self.V0,
                                          self.J0ci, self.E0, self.a0, tab, self.fe, self.dte]
        self._blk = _ext(dev).TshBlock(self._T, self._params(extra))
        self._dt_of = None

    def _params(self, extra):
        r"""Settings vector of the compiled block (layout in ``csrc/fex_solid_bind.h``)"""
        pad = lambda a: [float(x) for x in a] + [0.] * (MAXNT - self.N)
        p = [self.ne, self.N, int(getattr(self.material, 'nsv', 0)), 0 if self.gradient == 'fb' else 1,
             0 if self.length == 'fb' else 1,
             (0 if self.erosion == 'any' else 1) + (2 if self.bv_energy == 'trapezoid' else 0), self.dn, self.b_lin,
             self.b_quad, self._c, self.nub, self.cap, math.sqrt(1. + self.b_lin ** 2) - self.b_lin]
        p += pad(self.zeta) + pad(self.w)
        p = p + _material_params(self.material, extra)
        p += [0 if self.hg_plastic == 'elastic' else 1, self.hg_min]
        return [float(x) for x in p] + _ext_params(self.material, extra, ('volume', 'timestep', 'area'))

    def forces(self, s, dt):
        r"""Internal forces at the end of the increment, compiled (see
        :meth:`TShell8.forces <crashproof.explicit.tshell.TShell8.forces>`): updates the block
        state in place and adds to ``s.fint``

        Parameters
        ----------
        s : CrashSolver
            The solver.
        dt : float
            Time increment, in the time unit of the model.
        """
        h = getattr(self.material, 'h', None)
        al = 1. if h is None else h.alpha(dt)
        self._blk.forces(s.X0.contiguous(), s.u.contiguous(), s.v.contiguous(), s.fint, float(dt), float(al))
        self._keep_dt(s)

    def forces_dev(self, s, dt):
        r""":meth:`forces` with the increment ``dt`` a device scalar (device-time mode)

        Parameters
        ----------
        s : CrashSolver
            The solver.
        dt : 0-d tensor
            Time increment on the device, in the time unit of the model.
        """
        h = getattr(self.material, 'h', None)
        al = torch.ones_like(dt) if h is None else _hardening_alpha(h, dt)
        self._blk.forces_dev(s.X0.contiguous(), s.u.contiguous(), s.v.contiguous(), s.fint, torch.stack([dt, al], -1))
        self._keep_dt(s)

    def stable_dt_current(self, solver):
        r"""Element time steps on the current geometry, compiled (see
        :meth:`TShell8.stable_dt_current <crashproof.explicit.tshell.TShell8.stable_dt_current>`)

        Parameters
        ----------
        solver : CrashSolver
            The solver.

        Returns
        -------
        (ne,) tensor
            Time steps before the safety factor, in the time unit of the model.
        """
        if self._dt_of is None or self._dt_of != self._dt_state(solver):
            self._dt_of = None
            self._blk.dt(solver.X0.contiguous(), solver.u.contiguous())
        return self.dte


class FusedTet4(_FusedLoops, Tet4):
    r""":class:`~crashproof.explicit.tetpenta.Tet4` with compiled ``forces`` and ``stable_dt_current``

    The parameters are those of the torch block. ``pressure = 'element'`` runs the Tet4 kernel,
    ``pressure = 'nodal'`` the point-solid kernel of :class:`FusedTet10M` with the nodal average
    between two element passes."""

    def setup(self, solver):
        r"""Create the state tensors (torch block ``setup``) and the compiled block on the device
        of ``solver``

        Parameters
        ----------
        solver : CrashSolver
            The solver.

        Raises
        ------
        NotImplementedError
            For an unsupported material or a dtype other than ``torch.float64``.
        """
        r = why_not(self)
        if r:
            raise NotImplementedError('FusedTet4: ' + r)
        if solver.dtype != torch.float64:
            raise NotImplementedError('the compiled solid block works in float64')
        super().setup(solver)
        self._bind(solver)

    def _bind(self, solver):
        r"""Create the compiled block on the state tensors of the block (made contiguous)"""
        dev, ne = solver.dev, self.ne
        if self.pressure == 'nodal':
            return _FusedPoint._bind(self, solver)
        for name in ('sig', 'sig_loc', 'sv', '_dp', 'eint', 'evd', 'edis', 'V', 'active', 'failed_pts', 'V0',
                     'J0i', 'mfrac', 'edmd'):
            setattr(self, name, getattr(self, name).contiguous())
        f64 = dict(dtype=torch.float64, device=dev)
        self.fe = torch.zeros(ne, 4, 3, **f64)
        self.dte = torch.full((ne,), math.inf, **f64)
        tab, extra = _tab_buffer(self.material, dev)
        evd = _evd_buffer(self)
        self._T = _csr(self.conn, dev) + [self.sig, self.sig_loc, self.sv, self._dp, self.eint, evd,
                                          self.edis, self.V, self.active, self.failed_pts, self.V0, self.J0i,
                                          self.mfrac, tab, self.fe, self.dte, self.edmd,
                                          _opt(self, '_gradX', dev)]
        self._blk = _ext(dev).TetBlock(self._T, self._params(extra))
        self._dt_of = None

    def _params(self, extra):
        r"""Settings vector of the compiled block (layout in ``csrc/fex_solid_bind.h``)"""
        if self.pressure == 'nodal':
            return _FusedPoint._params(self, extra)
        p = [self.ne, int(getattr(self.material, 'nsv', 0)), 0 if self.stress_update == 'corotational' else 1,
             _bvf(self), 0 if self.erosion == 'any' else 1, self.b_lin, self.b_quad,
             self._c, math.sqrt(1. + self.b_lin ** 2) - self.b_lin]
        return [float(x) for x in p + _material_params(self.material, extra)] + _ext_params(self.material, extra) + _bound(self)

    def forces(self, s, dt):
        r"""Internal forces at the end of the increment, compiled (see
        :meth:`Tet4.forces <crashproof.explicit.tetpenta.Tet4.forces>`): updates the block
        state in place and adds to ``s.fint``

        Parameters
        ----------
        s : CrashSolver
            The solver.
        dt : float
            Time increment, in the time unit of the model.
        """
        al = _alpha_of(self.material, dt)
        if self.nodal_sum is not None:
            return self._forces_parts(s, torch.tensor([float(dt), float(al)], dtype=torch.float64, device=s.dev))
        self._blk.forces(s.X0.contiguous(), s.u.contiguous(), s.v.contiguous(), s.fint, float(dt), float(al))
        self._keep_dt(s)

    def forces_dev(self, s, dt):
        r""":meth:`forces` with the increment ``dt`` a device scalar (device-time mode)

        Parameters
        ----------
        s : CrashSolver
            The solver.
        dt : 0-d tensor
            Time increment on the device, in the time unit of the model.
        """
        al = _alpha_dev(self.material, dt)
        if self.nodal_sum is not None:
            return self._forces_parts(s, torch.stack([dt, al], -1))
        self._blk.forces_dev(s.X0.contiguous(), s.u.contiguous(), s.v.contiguous(), s.fint, torch.stack([dt, al], -1))
        self._keep_dt(s)

    def _forces_parts(self, s, dtv):
        r"""Forces with nodal pressure in a decomposed run: up to the averages at the nodes, their completion at
        the nodes of several partitions (:attr:`nodal_sum`), then the forces. ``dtv`` holds the increment and the
        coefficient of the rate filter"""
        x = (s.X0.contiguous(), s.u.contiguous(), s.v.contiguous(), s.fint, dtv)
        self._blk.forces_part(*x, 1)
        pv, vv, pa = self._T[23:26]
        self.nodal_sum.compiled(pv, vv, pa)
        self._blk.forces_part(*x, 2)
        self._keep_dt(s)

    def stable_dt_current(self, solver):
        r"""Element time steps on the current geometry, compiled (see
        :meth:`Tet4.stable_dt_current <crashproof.explicit.tetpenta.Tet4.stable_dt_current>`)

        Parameters
        ----------
        solver : CrashSolver
            The solver.

        Returns
        -------
        (ne,) tensor
            Time steps before the safety factor, in the time unit of the model.
        """
        if self._dt_of is None or self._dt_of != self._dt_state(solver):
            self._dt_of = None
            self._blk.dt(solver.X0.contiguous(), solver.u.contiguous(), solver.v.contiguous())
        return self.dte


class _FusedPoint(_FusedLoops):
    r"""Compiled ``forces`` and ``stable_dt_current`` of the point solids of
    :mod:`crashproof.explicit.tetpenta` (``PtBlock`` of ``csrc/fex_solid_pt.h``): Tet4 with
    ``pressure = 'nodal'``, Tet10M, Penta6"""
    _kind = {4: 0, 10: 1, 6: 2, 11: 3}                                                   # by the nodes of the element

    def setup(self, solver):
        r"""Create the state tensors (torch block ``setup``) and the compiled block on the device
        of ``solver``

        Raises
        ------
        NotImplementedError
            For an unsupported material or a dtype other than ``torch.float64``.
        """
        r = why_not(self)
        if r:
            raise NotImplementedError('%s: %s' % (type(self).__name__, r))
        if solver.dtype != torch.float64:
            raise NotImplementedError('the compiled solid block works in float64')
        super().setup(solver)
        self._bind(solver)

    def _gtab(self, dev):
        r"""Element tables of the kernel (Tet10M: ``msab``, ``rs``, ``lam``; Penta6: ``dNg``, ``dN0``)"""
        f64 = dict(dtype=torch.float64, device=dev)
        if self.nen == 11:
            h, nat = self._folded()
            return torch.cat((h.reshape(-1), nat.reshape(-1))).to(**f64).contiguous()
        if self.elem_type == 'tet10':
            msab, rs, lam = _tet10_tables()
            return torch.as_tensor(np.concatenate([msab.ravel(), rs.ravel(), lam.ravel()]), **f64).contiguous()
        if self.elem_type == 'wedge6':
            return torch.cat((self._dNg.reshape(-1), self._dN0.reshape(-1))).to(**f64).contiguous()
        return torch.zeros(0, **f64)

    def _bind(self, solver):
        r"""Create the compiled block on the state tensors of the block (made contiguous)"""
        dev, ne, ng, nen = solver.dev, self.ne, self.ng, self.nen
        for name in ('sig', 'sig_loc', 'sv', '_dp', 'eint', 'evd', 'edis', 'edmd', 'V', 'active', 'failed_pts',
                     'V0', 'J0i', 'mfrac'):
            setattr(self, name, getattr(self, name).contiguous())
        f64 = dict(dtype=torch.float64, device=dev)
        self.fe = torch.zeros(ne, nen, 3, **f64)
        self.dte = torch.full((ne,), math.inf, **f64)
        nodal = getattr(self, 'pressure', 'element') == 'nodal'
        z = torch.zeros(0, **f64)
        wk = torch.zeros(ne, ng, 27, **f64) if nodal else z
        if nen == 11:
            wk = self.hgs = self.hgs.contiguous()
        pv = torch.zeros(ne, **f64) if nodal else z
        vv = torch.zeros(ne, **f64) if nodal else z
        pa = torch.zeros(solver.nn, **f64) if nodal else z
        tab, extra = _tab_buffer(self.material, dev)
        gt = _FusedPoint._gtab(self, dev)
        evd = _evd_buffer(self)
        self._T = _csr(self.conn, dev) + [self.sig, self.sig_loc, self.sv, self._dp, self.eint, evd,
                                          self.edis, self.edmd, self.V, self.active, self.failed_pts, self.V0,
                                          self.J0i, self.mfrac, tab, gt, self.fe, self.dte, wk, pv, vv, pa,
                                          _opt(self, '_gradX', dev)]
        self._blk = _ext(dev).PtBlock(self._T, _FusedPoint._params(self, extra))
        self._dt_of = None

    def _params(self, extra):
        r"""Settings vector of the compiled block (layout in ``csrc/fex_solid_bind.h``)"""
        nodal = getattr(self, 'pressure', 'element') == 'nodal'
        p = [self.ne, int(getattr(self.material, "nsv", 0)), _FusedPoint._kind[self.nen], self.nen, self.ng,
             0 if self.stress_update == 'corotational' else 1, _bvf(self),
             0 if self.erosion == 'any' else 1, 1 if self.volumetric == 'mean' else 0, 1 if nodal else 0,
             self.b_lin, self.b_quad, self._c, math.sqrt(1. + self.b_lin ** 2) - self.b_lin]
        return [float(x) for x in p + _material_params(self.material, extra)] + _ext_params(self.material, extra) + _bound(self)

    def forces(self, s, dt):
        r"""Internal forces at the end of the increment, compiled (see
        :meth:`_PointSolid.forces <crashproof.explicit.tetpenta._PointSolid.forces>`): updates
        the block state in place and adds to ``s.fint``"""
        h = getattr(_base(self.material), 'h', None)
        al = 1. if h is None else h.alpha(dt)
        self._blk.forces(s.X0.contiguous(), s.u.contiguous(), s.v.contiguous(), s.fint, float(dt), float(al))
        self._keep_dt(s)

    def forces_dev(self, s, dt):
        r""":meth:`forces` with the increment ``dt`` a device scalar (device-time mode)"""
        h = getattr(_base(self.material), 'h', None)
        al = torch.ones_like(dt) if h is None else _hardening_alpha(h, dt)
        self._blk.forces_dev(s.X0.contiguous(), s.u.contiguous(), s.v.contiguous(), s.fint, torch.stack([dt, al], -1))
        self._keep_dt(s)

    def stable_dt_current(self, solver):
        r"""Element time steps on the current geometry, compiled (see
        :meth:`_PointSolid.stable_dt_current
        <crashproof.explicit.tetpenta._PointSolid.stable_dt_current>`)"""
        if self._dt_of is None or self._dt_of != self._dt_state(solver):
            self._dt_of = None
            self._blk.dt(solver.X0.contiguous(), solver.u.contiguous(), solver.v.contiguous())
        return self.dte


class FusedTet10M(_FusedPoint, Tet10M):
    r""":class:`~crashproof.explicit.tetpenta.Tet10M` with compiled ``forces`` and
    ``stable_dt_current`` (same parameters)"""


class FusedC3D10M(_FusedPoint, C3D10M):
    r""":class:`~crashproof.explicit.c3d10m.C3D10M` with compiled ``forces`` and
    ``stable_dt_current`` (same parameters)"""


class FusedPenta6(_FusedPoint, Penta6):
    r""":class:`~crashproof.explicit.tetpenta.Penta6` with compiled ``forces`` and
    ``stable_dt_current`` (same parameters)"""


def fuse_solids(model, strict=False):
    r"""Switch the solid and cohesive blocks of a model to their compiled versions, in place

    The blocks are those of the types :class:`Hex8R`, :class:`~crashproof.explicit.foam.Hex8RAxes`,
    :class:`TShell8`, :class:`Tet4`, :class:`Tet10M`, :class:`Penta6` and :class:`Cohesive8` for which
    :func:`supported` is ``True``.

    Parameters
    ----------
    model : CrashModel
        Model, before the solver is created.
    strict : bool, optional
        Raise ``NotImplementedError`` for a block of these types that has no compiled version.
        Default ``False``: such blocks stay in torch.

    Returns
    -------
    n : int
        Number of blocks switched.
    kept : list of (int, str, str)
        Blocks that stay in torch: index in ``model.blocks``, class name and reason (all the
        blocks that are not compiled, also those of other types).
    """
    n, kept = 0, []
    for i, b in enumerate(model.blocks):
        t = type(b)
        if t.__name__.startswith('Fused'):
            continue
        if t in (Hex8R, Hex8RAxes, Cohesive8, TShell8, Tet4, Tet10M, C3D10M, Penta6):
            r = why_not(b)
            if not r:
                b.__class__ = {Hex8R: FusedHex8R, Hex8RAxes: FusedHex8RAxes, Cohesive8: FusedCohesive8,
                               TShell8: FusedTShell8, Tet4: FusedTet4, Tet10M: FusedTet10M, C3D10M: FusedC3D10M, Penta6: FusedPenta6}[t]
                n += 1
                continue
            if strict:
                raise NotImplementedError('block %d (%s): %s' % (i, t.__name__, r))
            kept.append((i, t.__name__, r))
        else:
            kept.append((i, t.__name__, 'no compiled version of %s' % t.__name__))
    return n, kept
