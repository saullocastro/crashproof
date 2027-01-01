r"""
Compiled shell blocks (:mod:`crashproof.explicit.fused_shell`)
==============================================================

:class:`FusedShell4`, :class:`FusedShellQEPH`, :class:`FusedShell3` and :class:`FusedShell4FI` are
:class:`~crashproof.explicit.shell4.Shell4`, :class:`~crashproof.explicit.shell4.ShellQEPH`,
:class:`~crashproof.explicit.shell3.Shell3` and :class:`~crashproof.explicit.shell4fi.Shell4FI` whose ``forces`` and ``stable_dt_current`` run in a compiled extension (``csrc/fex_shell.h``, one thread per element, CPU with OpenMP or
CUDA) instead of vectorised torch. The solver (:class:`~crashproof.explicit.solver.CrashSolver`)
is unchanged: it calls ``block.forces(solver, dt)`` as for the torch blocks. The results equal
those of the torch blocks to round-off.

Each call runs two loops: the element loop updates the state of the block in place (``sig``,
``sv``, ``tau``, ``thk``, ``off``, ``active``, the resultants, the hourglass state, the
energies) and writes the nodal forces and moments of each element, in global axes, into its
own rows of ``fe`` (ne, 4, 6), (ne, 3, 6) for the triangles; the node loop then adds them to ``solver.fint`` and
``solver.mint`` node by node in the order of the flattened connectivity (the order of
``index_add_`` in the torch blocks), so the sums do not depend on the thread schedule and need
no atomic operations. The element loop also stores the element time steps of the current
geometry, which :meth:`stable_dt_current` returns at the next increment without a second pass
when ``solver.u`` has not changed since.

Supported: the point materials :class:`~crashproof.explicit.plane_stress.ElasticPlaneStress`
and :class:`~crashproof.explicit.plane_stress.J2JohnsonCookPlaneStress` (``iplas`` 0 and 1,
``return_map`` ``'converged'`` and ``'radioss'``, all strain-rate options) with 1 to 10 points
through the thickness; layered sections (:class:`~crashproof.explicit.composite.LayeredSection`,
up to ``MAXN = 32`` points and ``MAXPLY = 4`` ply materials) of
:class:`~crashproof.explicit.composite.OrthotropicPlaneStress`,
:class:`~crashproof.explicit.composite.TsaiWuCompSh` (all options of the class: Tsai-Wu
return, hardening, strain-rate effect and filter, tensile damage, stress decay of failed
points, every ``Ioff`` rule, ``P_thick_fail`` by fraction and by count) and
:class:`~crashproof.explicit.ply_damage.PlyDamage` plies (with
:class:`~crashproof.explicit.ply_damage.HashinCriterion`, or
:class:`~crashproof.explicit.ply_damage.PuckCriterion` in its closed form; all options:
viscous regularisation, ``dmax``, ``shear``, immediate or progressive removal; the dissipated
energy in ``edis``, hence ``ALLDMD``) and :class:`~crashproof.explicit.composite.CCF3DPlaneStress`
plies (the ccf3d model in plane stress, any ``search`` mode, the crack-band length of the PROPS
or `\sqrt{|A|}`); a :class:`~crashproof.explicit.failure.FailureMaterial` around
:class:`~crashproof.explicit.plane_stress.J2JohnsonCookPlaneStress` with 1 to ``MAXFLD = 4``
:class:`~crashproof.explicit.failure.FLDFailure` criteria (forming limit curves of any length,
``Ifail_sh`` 1, 2 and 3, engineering or true abscissae, ``P_thick_fail`` by weight and by count,
``charlen_current``); the same J2 material with adiabatic heating (``thermal``) and
:class:`~crashproof.explicit.tabulated.TabulatedJ2PlaneStress` (all options, up to 16 rate curves); a
FailureMaterial around any of these J2 materials with 1 to 6 criteria of
:mod:`crashproof.explicit.failure` and at most one
:class:`~crashproof.explicit.ductile.DuctileDamage`, in any order (see *General failure*); :class:`~crashproof.explicit.anisotropic.AnisotropicPlaneStress` (Hill, Barlat 1989,
Yld2000-2d, every hardening, rate definition and return), alone or in such a FailureMaterial (see *Anisotropic
yield*); thickness update, erosion, all options of the blocks except the damage-reduced time step
(``set_dt_delete(damaged=True)``) of Shell3. Not supported: other materials and ply materials (e.g. Puck with ``method='search'``, subclasses;
:func:`fuse_model` leaves such blocks in torch and :func:`why_not` gives the reason). The
attributes ``_sv_old`` of the torch blocks and ``material.last_yield`` are not maintained.

Notes
-----
Layered sections: the compiled block reads the cosines and sines of the ply angles of each
point (``section._cs``, (ne, N)) and the transverse shear stiffness ``section.Gts`` (ne, 2, 2)
that the torch section computed when the block was set up (``bind``), so both evaluate the
same rotations; the ply materials and the deletion rule of the section are settings of the
block (``_layered_params``). At each point the strain increment and the stress of the start
are rotated into the ply axes (:func:`~crashproof.explicit.composite.rotate_strain`,
:func:`~crashproof.explicit.composite.rotate_stress`), the ply material is updated there and the
stress is rotated back, as :meth:`~crashproof.explicit.composite.LayeredSection.update`; the
element deletion is decided from the state of the end of the increment of all points, as
:meth:`~crashproof.explicit.composite.LayeredSection.delete_flag`; with ``erosion =
'immediate'`` the erosion factor of a failed element is set to 0 at once (the resultants of
the increment vanish and the element is inactive from the next one), otherwise to 0.8 as for
the other materials. PlyDamage plies receive the characteristic length `\sqrt{|A|}` of the
element and keep the 27 state variables of :data:`~crashproof.explicit.ply_damage.SV` in the
same layout, so torch and compiled states are interchangeable; the constants of the criteria
are evaluated in Python as in the torch expressions (:func:`_ply_damage_params`).
CCF3DPlaneStress plies keep the 31 state variables of the VUMAT; the compiled ply solves the
thickness strain of `\sigma_{33} = 0` with the expressions of
:meth:`~crashproof.explicit.composite.CCF3DPlaneStress.thickness_strain` and calls the ccf3d
core of ``csrc/ccf3d.cuh`` (the port of the VUMAT used by the coupon solver,
:mod:`crashproof.fused`), whose constants (``CCF3DProps``, 6.2 kB with the trigonometric
tables of the plane search) are built from the PROPS by ``ccf3d_init``; it searches the
fracture plane wherever the bound fails, as ``search='compact'`` (a torch ``search`` capacity
below the number of such points is approximate, the compiled ply is not).

**FLD failure.** A FailureMaterial with FLD criteria is the template instance ``LAY = 3`` of the
kernel (the other blocks keep their code). At each point the J2 material is updated (from zero
stress at a point already failed), then, as :meth:`FailureMaterial.update
<crashproof.explicit.failure.FailureMaterial.update>` and :meth:`FLDFailure.evaluate
<crashproof.explicit.failure.FLDFailure.evaluate>`: the total in-plane strain
`\boldsymbol\varepsilon \mathrel{+}= \Delta\boldsymbol\varepsilon`, the element length of the
time step on the geometry of the increment (kept from the first increment unless
``charlen_current``; FLD does not use it), the principal strains
`\varepsilon_{maj,min} = (\varepsilon_{11} + \varepsilon_{22})/2 \pm
\sqrt{((\varepsilon_{11} - \varepsilon_{22})/2)^2 + (\gamma_{12}/2)^2}`, the limit
`\mathrm{FLC}(\varepsilon_{min})` (linear between the points, extrapolated with the end
segments), the damage `\varepsilon_{maj}/\mathrm{FLC}` and the flag `\varepsilon_{maj} \ge
\mathrm{FLC}` (``Ifail_sh = 3``: only the mid-surface point of an odd ``N``); a failed point
has zero stress and no dissipation. The element is flagged when, for a criterion, the
thickness weight of its failed points reaches the effective ``pthk`` (``P_thick_fail``
`\ge 0`) or their fraction reaches `|pthk|` (`< 0`), as
:meth:`~crashproof.explicit.failure.FailureMaterial.element_failed`, and removed progressively.
The curves are an element tensor of the block (abscissae then ordinates per criterion); the
settings add 0.4 kB to the kernel parameters. This instance holds for criteria that are all FLD,
with progressive removal and the time-step length; anything else takes the next one.

**General failure.** Tabulated or heated J2 materials and FailureMaterials with any criteria are the
template instance ``LAY = 4`` (``csrc/fex_shell_fm.h``: ``sm_update`` the plane-stress returns with any
hardening, ``fm_point`` :meth:`FailureMaterial.update
<crashproof.explicit.failure.FailureMaterial.update>`). Hardening curves, heating and criteria are the
functions of the compiled solids (:mod:`crashproof.explicit.fused_solid`), with the same settings
(``ShellMat``, in the device buffer of the ply materials) and tables (an element tensor of the
block); ductile damage books its part of ``edis`` in ``edmd`` (``ALLDMD``). The element is removed at once with
``erosion = 'immediate'`` (:func:`~crashproof.explicit.ductile.ductile_material`), else progressively.
FailureMaterials around other shell materials stay in torch with the reason.

**Anisotropic yield.** The template instance ``LAY = 5`` (``csrc/fex_shell_an.h``) holds
:class:`~crashproof.explicit.anisotropic.AnisotropicPlaneStress` alone and in a FailureMaterial. The strain
increment and the stress are rotated into the sheet axes with the angle of each element that ``bind`` computed
in torch. Hill with ``return_map = 'auto'`` uses the scalar return of the torch class; the other yield
functions solve the same return equations as the torch class with the derivatives of the yield function in
closed form (torch: its own expressions), to the relative tolerance `10^{-12}`. Compiled and torch results
therefore agree to that tolerance, not to the last bits.

**Triangles.** ``csrc/fex_shell_tri.h`` has the kinematics, forces, time step and lumping of Shell3 and calls the
through-thickness integration of the quadrilaterals (the same code, template instances of their own: ``LAY`` 0, 2,
4, 5), so every material above is available to it. Layered sections without ccf3d plies use the instance 2, FLD-only
FailureMaterials the instance 4. As in torch, the time step is that of the initial geometry, or less where an element has become stiffer
(``Shell3.stable_dt_current``); with a time-step option (``dt_delete``, ``dt_delete_ratio``) it is that of the current size.

**Fully integrated shell.** ``csrc/fex_shell_fi.h`` is a kernel of its own, in the modules ``shell4fi_cpu`` and
``shell4fi_cuda``. It takes elastic and J2 materials (Johnson-Cook, tabulated, heated), alone or in a
FailureMaterial, with 1 to ``MAXN_FI = 15`` points; layered sections and anisotropic sheets stay in torch. The
bilinear fields enter by their four modes, `q(\xi, \eta) = q_0 + \xi q_x + \eta q_y + \xi\eta q_h`, so
`q_{,\xi} = q_x + \eta q_h` and `q_{,\eta} = q_y + \xi q_h`, and with the rows `\boldsymbol G^i` of
`\boldsymbol F_0^{-1}` and `C_{ik} = \boldsymbol G^i \cdot \boldsymbol d_{,k}` the gradients of
:class:`~crashproof.explicit.shell4fi.Shell4FI` are

.. math::
    \boldsymbol L_0 = \boldsymbol v_{,\xi} \otimes \boldsymbol G^1 + \boldsymbol v_{,\eta} \otimes \boldsymbol G^2
    + \boldsymbol\beta \otimes \boldsymbol G^3, \qquad
    \boldsymbol L_1 = \sum_{k = \xi, \eta} \left(\boldsymbol\beta_{,k} - C_{1k} \boldsymbol v_{,\xi}
    - C_{2k} \boldsymbol v_{,\eta} - C_{3k} \boldsymbol\beta\right) \otimes \boldsymbol G^k ,

a few dyads per Gauss point in place of nodal operators; the forces are the transpose. On the CPU one thread takes 8, 4 or 2
elements at a time, by the instruction set that the processor has (AVX-512, AVX2, else SSE2 or NEON; ``csrc/fex_simd.h``).
Each operation acts on every element alone and there is no fused multiply-add, so the result does not depend on the
instruction set, the number of threads or the neighbours of an element, bit for bit. A point below the flow stress costs the
trial stress, one power and one comparison. The return runs only where one of the elements taken together flows. Heated materials,
materials with tension failure, the tabulated returns other than ``'converged'`` with ``iplas = 1``, and
FailureMaterials are updated one point after the other by the code of ``LAY = 4``. The damage part of the dissipated energy
(``edmd``) is not kept, as in the torch block.

**Ply buffer.** The ply materials of a block (``MAXPLY`` ``PlyMat`` and ``MAXPLY``
``CCF3DProps``, 27 kB) are copied once, when the block is created, into a ``uint8`` tensor on
the device of the block and reached from the kernel through two pointers of ``ShellParams``
(``ply``, ``ccf``), the same for every thread, read-only. The kernel parameter block
(``ShellParams``, ``ShellArrays`` and two doubles) is therefore 1,536 bytes (3,496 before, with
the plies inside), well under the 4 KB limit of kernel arguments (a ``static_assert`` in
``csrc/fex_shell_k.cuh``), and further ply models only grow the buffer. The arithmetic does
not change: the blocks that compiled before give bitwise the same results on the CPU
(``verif/crash/fused/bitwise_shell.py``). The CUDA kernels are separate template instances
(``LAY`` 0 point material, 1 layered section, 2 layered section with CCF3DPlaneStress plies, 3 and 4
as above),
so the ccf3d code does not enter the register use of the other blocks.

The extension is compiled on first use (:mod:`crashproof.ext_build`) and cached in
``$FEX_BUILD_DIR/shell_cpu`` or ``shell_cuda`` (default ``~/.cache/crashproof_build``);
``TORCH_CUDA_ARCH_LIST`` defaults to ``8.0`` and ``FEX_NOFMAD`` adds ``-fmad=false``, as in
:mod:`crashproof.fused`.
"""
import math
import weakref

import numpy as np
import torch

from ..ext_build import load_ext
from .anisotropic import (AnisotropicPlaneStress, Barlat89Yield, HillYield, SwiftHardening, SwiftVoceHardening,
                          TableHardening, Yld2000Yield, _binom)
from .composite import CCF3DPlaneStress, LayeredSection, OrthotropicPlaneStress, TsaiWuCompSh
from . import fused_solid as _fs
from .failure import FailureMaterial, FLDFailure
from .ply_damage import HashinCriterion, PlyDamage, PuckCriterion
from .plane_stress import AdiabaticHeating, ElasticPlaneStress, J2JohnsonCookPlaneStress, JohnsonCookHardening
from .tabulated import TabulatedHardening, TabulatedJ2PlaneStress
from .shell3 import Shell3
from .shell4 import Shell4, ShellQEPH
from .shell4fi import Shell4FI

__all__ = ['FusedShell3', 'FusedShell4', 'FusedShell4FI', 'FusedShellQEPH', 'fuse_model', 'supported', 'why_not']

MAXN = 32          # points through the thickness of the compiled block (csrc/fex_shell.h)
MAXN_RULE = 10     # thickness_rule (non-layered materials; 11-15 points run in the torch block)
MAXN_FI = 15       # the same of Shell4FI
MAXPLY = 4         # ply materials of a layered section
MAXSVL = 31        # state variables per point of a layered section
NPLYPAR = 90       # settings per ply material (layout in csrc/fex_shell_bind.h)
MAXFLD = 4         # FLD criteria of a FailureMaterial on a point material
NFAILP = 6 + 5 * MAXFLD + MAXN   # its settings (layout in csrc/fex_shell_bind.h)
NMATB = 24 + 2 * _fs.MAXRATE + 1   # hardening of the J2 materials of the general instance (fex_solid_ext.h)
NANMAT = 63        # an AnisotropicPlaneStress (AnMat, csrc/fex_shell_an.h)
NSMAT = 7 + _fs.MAXCRIT + MAXN + NMATB + _fs.NMATX + 1 + NANMAT   # all its settings (csrc/fex_shell_bind.h)

# attributes the compiled path reproduces (as fused_solid._KNOWN; ``last_yield`` is an output)
_J2PS = {'E', 'nu', 'rho', 'G', 'A11', 'wave_modulus', 'thermal', 'nsv', 'temperature_index', '_heat', 'h', 'iplas',
         'tol', 'maxit', 'return_map', 'last_yield', 'abaqus_name'}
_KNOWN = {J2JohnsonCookPlaneStress: _J2PS,
          TabulatedJ2PlaneStress: _J2PS | {'eps_t1', 'eps_t2', 'eps_f', 'tension'},
          FLDFailure: {'x', 'y', 'ifail_sh', 'pthk'},
          AnisotropicPlaneStress: {'E', 'nu', 'rho', 'G', 'A11', 'wave_modulus', 'yld', 'h', 'rate', 'return_map', 'ce',
                                   'e_inf', 'eps_t', 'eps_m', 'tol', 'maxit', 'ref', 'phi', 'psi', 'last_yield', '_B',
                                   '_Binv', '_lam', 'abaqus_name'},
          HillYield: {'A11', 'A22', 'A1122', 'A12', 'P', '_rho'},
          Barlat89Yield: {'a', 'c', 'h', 'p', 'm', '_rho'},
          Yld2000Yield: {'alpha', 'a', 'L1', 'L2', '_rho'},
          SwiftHardening: {'A', 'eps0', 'n', 'sig_max', 'eps_max', 'm', 'eps_dot0', 'c', 'a'},
          SwiftVoceHardening: {'al', 'A', 'eps0', 'n', 'K0', 'Q', 'beta', 'cs', 'ps', 'c', 'fcut', 'vp', 'eps_max', 'a'},
          TableHardening: _fs._KNOWN[TabulatedHardening]}
_J2 = (J2JohnsonCookPlaneStress, TabulatedJ2PlaneStress)
_BLOCKS = (Shell4, ShellQEPH, Shell3, Shell4FI)


def _ext(device):
    r"""Compiled extension module (``ShellBlock`` class) for a device type, built on first
    use (:func:`crashproof.ext_build.load_ext`)

    Parameters
    ----------
    device : torch.device
        ``'cuda'`` selects the CUDA module, anything else the CPU one.

    Returns
    -------
    module
    """
    return load_ext('shell_' + ('cuda' if device.type == 'cuda' else 'cpu'))


def _ply_supported(m):
    r"""``True`` for a ply material with a compiled version: :class:`OrthotropicPlaneStress`,
    :class:`TsaiWuCompSh`, or :class:`PlyDamage` with a :class:`HashinCriterion` or a
    :class:`PuckCriterion` of ``method = 'closed'`` (exact types; the angle search stays in
    torch), or :class:`CCF3DPlaneStress` (exact type, any ``search`` mode: the compiled ply
    searches the fracture plane at every point whose bound fails, as ``search='compact'``)"""
    if type(m) in (OrthotropicPlaneStress, ElasticPlaneStress, TsaiWuCompSh, CCF3DPlaneStress):
        return True
    if type(m) is not PlyDamage:
        return False
    c = m.criterion
    if type(c) is HashinCriterion:
        return True
    return type(c) is PuckCriterion and c.method == 'closed'


def _layered_supported(mat):
    r"""``True`` if the compiled block supports the :class:`LayeredSection` ``mat``: at most
    ``MAXN`` points, ``MAXPLY`` ply materials of the exact types :class:`OrthotropicPlaneStress`,
    :class:`TsaiWuCompSh` and :class:`PlyDamage` (Hashin, or Puck in closed form), area
    characteristic length; progressive or immediate removal"""
    if mat.N > MAXN or len(mat._groups) > MAXPLY or int(mat.nsv) > MAXSVL:
        return False
    if getattr(mat, 'charlen_source', 'area') != 'area':
        return False
    return all(_ply_supported(m) for m, _ in mat._groups)


def _ply_reason(m):
    r"""Why the ply material ``m`` has no compiled version ('' when it has one)"""
    if _ply_supported(m):
        return ''
    known = (OrthotropicPlaneStress, ElasticPlaneStress, TsaiWuCompSh, CCF3DPlaneStress, PlyDamage)
    if isinstance(m, known) and type(m) not in known:
        return 'ply material %s is a subclass of %s (only the exact classes are compiled)' % (
            type(m).__name__, [k for k in known if isinstance(m, k)][0].__name__)
    if type(m) is PlyDamage:
        c = m.criterion
        if type(c) is PuckCriterion:
            return "PlyDamage with PuckCriterion(method=%r) (only 'closed' is compiled)" % c.method
        return 'PlyDamage with criterion %s (Hashin and Puck are compiled)' % type(c).__name__
    return 'ply material %s has no compiled version' % type(m).__name__


def _point_material(mat):
    r"""The point material: the material wrapped by a :class:`FailureMaterial`, else ``mat``"""
    return mat.material if type(mat) is FailureMaterial else mat


def _unknown(obj):
    r"""Attributes of ``obj`` that the compiled path does not know (empty set: all known)"""
    return set(vars(obj)) - (_KNOWN.get(type(obj)) or _fs._KNOWN[type(obj)])


def _j2_reason(m):
    r"""Why the J2 plane-stress material ``m`` has no compiled version (``''``: it has one)"""
    name = type(m).__name__
    if _unknown(m):
        return 'material %s with attributes unknown to the compiled path: %s' % (name, ', '.join(sorted(_unknown(m))))
    th, h = m.thermal, m.h
    if th is not None and (type(th) is not AdiabaticHeating or _unknown(th)):
        return 'material %s with heating %s has no compiled version' % (name, type(th).__name__)
    if type(h) is not (TabulatedHardening if type(m) is TabulatedJ2PlaneStress else JohnsonCookHardening):
        return 'material %s with hardening %s has no compiled version' % (name, type(h).__name__)
    if _unknown(h):
        return 'hardening %s with attributes unknown to the compiled path: %s' % (
            type(h).__name__, ', '.join(sorted(_unknown(h))))
    if type(h) is TabulatedHardening and h.nrate > _fs.MAXRATE:
        return 'more than %d yield curves' % _fs.MAXRATE
    return ''


def _aniso_reason(m):
    r"""Why the :class:`AnisotropicPlaneStress` ``m`` has no compiled version (``''``: it has one)"""
    for o, known, what in ((m, (AnisotropicPlaneStress,), 'material'),
                           (m.yld, (HillYield, Barlat89Yield, Yld2000Yield), 'yield function'),
                           (m.h, (SwiftHardening, SwiftVoceHardening, TableHardening, TabulatedHardening,
                                  JohnsonCookHardening), 'hardening')):
        if type(o) not in known:
            return '%s %s of an anisotropic material has no compiled version' % (what, type(o).__name__)
        if _unknown(o):
            return '%s %s with attributes unknown to the compiled path: %s' % (
                what, type(o).__name__, ', '.join(sorted(_unknown(o))))
    if isinstance(m.h, TabulatedHardening) and m.h.nrate > _fs.MAXRATE:
        return 'more than %d yield curves' % _fs.MAXRATE
    return ''


def _fail_reason(block, mat):
    r"""Why a :class:`FailureMaterial` on a shell block stays in torch (``''``: compiled)"""
    if type(mat.material) not in _J2 + (AnisotropicPlaneStress,):
        return ('FailureMaterial around %s on a shell has no compiled version (the J2 materials with Johnson-Cook or '
                'tabulated hardening and the anisotropic one are)' % type(mat.material).__name__)
    if _unknown(mat):
        return 'FailureMaterial with attributes unknown to the compiled path: %s' % ', '.join(sorted(_unknown(mat)))
    if not 1 <= len(mat.criteria) <= _fs.MAXCRIT:
        return 'FailureMaterial with %d criteria (the compiled path takes 1 to %d)' % (len(mat.criteria), _fs.MAXCRIT)
    if len(mat._split) > 1:
        return 'FailureMaterial with more than one DuctileDamage criterion (the compiled path has the settings of one)'
    for c in mat.criteria:
        if type(c) is FLDFailure:
            r = ('FLDFailure with attributes unknown to the compiled path: %s' % ', '.join(sorted(_unknown(c)))
                 if _unknown(c) else '')
        else:
            r = _fs._criterion_reason(mat, c)
        if r:
            return r
    if mat.npts != block.N:
        return 'FailureMaterial with npts = %d on a shell of %d points' % (mat.npts, block.N)
    if mat.nsv > _fs.MAXSVS:
        return 'FailureMaterial with more than %d state variables' % _fs.MAXSVS
    return ''


def _general(mat):
    r"""``True`` if the point material or FailureMaterial ``mat`` runs in the general instance of the
    kernel (``LAY = 4``, or 5 with an :class:`AnisotropicPlaneStress`): tabulated hardening, adiabatic
    heating, anisotropic plasticity, or a FailureMaterial other than 1 to ``MAXFLD`` FLD criteria with progressive removal and the length of the time step (``LAY =
    3``)"""
    m = _point_material(mat)
    if type(m) in (TabulatedJ2PlaneStress, AnisotropicPlaneStress) or getattr(m, 'thermal', None) is not None:
        return True
    return type(mat) is FailureMaterial and not (
        len(mat.criteria) <= MAXFLD and all(type(c) is FLDFailure for c in mat.criteria)
        and getattr(mat, 'erosion', 'progressive') != 'immediate' and mat.charlen_source == 'timestep')


def why_not(block):
    r"""Why ``block`` stays in torch under :func:`fuse_model` (``''`` if it is supported)

    Parameters
    ----------
    block : Shell4, ShellQEPH, Shell3 or Shell4FI

    Returns
    -------
    str
        The reason.
    """
    if type(block) not in _BLOCKS + (FusedShell4, FusedShellQEPH, FusedShell3, FusedShell4FI):
        return 'block %s is not a Shell4, ShellQEPH, Shell3 or Shell4FI' % type(block).__name__
    if isinstance(block, Shell3) and block.dt_damaged:
        return 'Shell3 with the time step on the damaged moduli (dt_damaged)'
    mat = block.material
    fi = isinstance(block, Shell4FI)
    if fi and type(_point_material(mat)) in (LayeredSection, AnisotropicPlaneStress):
        return 'Shell4FI with material %s (the elastic and the J2 materials are compiled)' % type(_point_material(mat)).__name__
    if type(mat) is LayeredSection:
        if mat.N > MAXN:
            return 'layered section with %d points (at most %d compiled)' % (mat.N, MAXN)
        if len(mat._groups) > MAXPLY:
            return 'layered section with %d ply materials (at most %d compiled)' % (len(mat._groups), MAXPLY)
        if int(mat.nsv) > MAXSVL:
            return 'layered section with %d state variables per point (at most %d compiled)' % (int(mat.nsv), MAXSVL)
        if getattr(mat, 'charlen_source', 'area') != 'area':
            return "layered section with charlen_source=%r (only 'area' is compiled)" % mat.charlen_source
        for m, _ in mat._groups:
            r = _ply_reason(m)
            if r:
                return r
        return ''
    if type(mat) is FailureMaterial:
        r = _fail_reason(block, mat)
        if r:
            return r
        mat = mat.material
    if type(mat) not in _J2 + (ElasticPlaneStress, AnisotropicPlaneStress):
        return 'material %s has no compiled shell version' % type(mat).__name__
    if hasattr(mat, 'zeta'):
        return 'material %s with its own points through the thickness' % type(mat).__name__
    if type(mat) is not ElasticPlaneStress:
        r = _aniso_reason(mat) if type(mat) is AnisotropicPlaneStress else _j2_reason(mat)
        if r:
            return r
    nmax = MAXN_FI if fi else MAXN_RULE
    if block.N > nmax:
        return '%d points through the thickness (at most %d compiled for a point material)' % (block.N, nmax)
    return ''


def supported(block):
    r"""Whether a shell block has a compiled version

    The block is a :class:`~crashproof.explicit.shell4.Shell4`,
    :class:`~crashproof.explicit.shell4.ShellQEPH`, :class:`~crashproof.explicit.shell3.Shell3` or
    :class:`~crashproof.explicit.shell4fi.Shell4FI` (elastic and J2 materials only), or the
    compiled class of one of them (exact types, no other subclass), and its material is one of:

    * :class:`~crashproof.explicit.plane_stress.ElasticPlaneStress`;
    * :class:`~crashproof.explicit.plane_stress.J2JohnsonCookPlaneStress`,
      :class:`~crashproof.explicit.tabulated.TabulatedJ2PlaneStress` or
      :class:`~crashproof.explicit.anisotropic.AnisotropicPlaneStress`, alone or in a
      :class:`~crashproof.explicit.failure.FailureMaterial`;
    * a :class:`~crashproof.explicit.composite.LayeredSection` of at most ``MAXN`` points and ``MAXPLY`` ply
      materials of the types :class:`~crashproof.explicit.composite.OrthotropicPlaneStress`,
      :class:`~crashproof.explicit.composite.TsaiWuCompSh`,
      :class:`~crashproof.explicit.ply_damage.PlyDamage` and
      :class:`~crashproof.explicit.composite.CCF3DPlaneStress`.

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


class _FusedShellMixin:
    r"""``setup``, ``forces`` and ``stable_dt_current`` of the compiled shell blocks"""

    def setup(self, solver):
        r"""Create the state tensors (torch block ``setup``) and the compiled block on the device
        of ``solver``

        Raises
        ------
        NotImplementedError
            For an unsupported material or a dtype other than ``torch.float64``.
        """
        if not supported(self):
            raise NotImplementedError('%s: material %s not supported by the compiled shell block'
                                      % (type(self).__name__, type(self.material).__name__))
        if solver.dtype != torch.float64:
            raise NotImplementedError('the compiled shell block works in float64')
        super().setup(solver)
        self._bind(solver)

    def _bind(self, solver):
        r"""Compiled block on the state tensors of the block"""
        dev, ne = solver.dev, self.ne
        f64 = dict(dtype=torch.float64, device=dev)
        self._qeph = isinstance(self, ShellQEPH)
        tri = isinstance(self, Shell3)
        if tri:   # no hourglass state; estab: time step on the initial geometry
            self._estab = self._dte0 if self._dt_rel > 0 else torch.zeros(ne, **f64)
            hg = torch.zeros(ne, 3, **f64)
        else:
            self._estab = self.estab if self._qeph else torch.zeros(ne, **f64)
            hg = self.hgs if self._qeph else self.hgf
        conn = self.conn.reshape(-1)
        order = np.argsort(conn, kind='stable')         # rows 4 e + a of each node, increasing
        nodes, counts = np.unique(conn, return_counts=True)
        nptr = np.concatenate(([0], np.cumsum(counts)))
        i32 = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.int32, device=dev)
        self.fe = torch.zeros(ne, self.conn.shape[1], 6, **f64)
        self.dte = torch.full((ne,), math.inf, **f64)
        for name in ('thk', 'sig', 'sv', 'off', 'tau', 'Nres', 'Mres', 'Qres', 'eint', 'ehg', 'edis', 'edmd') \
                + ('taud' if tri else 'mdr', 'edrill'):
            setattr(self, name, getattr(self, name).contiguous())
        mdr = self.taud if tri else self.mdr
        if self._qeph:
            self.hgd = self.hgd.contiguous()
        hgd = self.hgd if self._qeph else torch.zeros(ne, 7, **f64)
        if tri and self._kdr is not None:            # stiffness of the drill penalty, in the place of the stresses that Shell3 does not have
            hgd = self._kdr.contiguous()
        if isinstance(self.material, LayeredSection):
            # the ply angles and the transverse shear stiffness of the torch section (bound to
            # this block in setup), so that both evaluate the same rotations
            c, sn = self.material._angles(ne, self.thk)
            lay = [c.contiguous(), sn.contiguous(), self.material.Gts.contiguous()]
        elif type(_point_material(self.material)) is AnisotropicPlaneStress:   # rolling direction at the points
            c, sn = _point_material(self.material)._angles(ne * self.N, self.thk)
            lay = [c.contiguous(), sn.contiguous(), torch.zeros(0, **f64)]
        else:
            lay = [torch.zeros(0, **f64)] * 3
        self._T = [i32(self.conn), i32(nodes), i32(nptr), i32(order), self.thk, self.sig, self.sv, self.off,
                   self.active, self.tau, self.Nres, self.Mres, self.Qres, hg.contiguous(), self.eint, self.ehg,
                   self.edis, self._estab, self.fe, self.dte, mdr, self.edrill, hgd] + lay
        # drilling stiffness on the initial geometry (constant per element; empty: current); Shell3: t0
        if tri:
            kdr = torch.as_tensor(self.t0, **f64).contiguous()
        else:
            kdr = self.drilling_stiffness(self.A0).contiguous() \
                if self.drilling > 0. and self.drill_geometry == 'initial' else torch.zeros(0, **f64)
        self._T.append(kdr)
        fm = self.material
        extra = None
        if _general(fm) or (tri and type(fm) is FailureMaterial):   # hardening curves and tables of the failure criteria
            tab, extra = _fs._tab_buffer(fm, dev)
            self._T.append(tab)
        else:              # FLD curves of a FailureMaterial: per criterion the abscissae, then the ordinates
            crv = [torch.cat([c.x.double(), c.y.double()]) for c in fm.criteria] if type(fm) is FailureMaterial else []
            self._T.append(torch.cat(crv).to(dev).contiguous() if crv else torch.zeros(0, **f64))
        # viscous hourglass forces of the last increment (hg_visc_energy 'trapezoid')
        hgv = not tri and self.hg_visc_energy == 'trapezoid'
        if hgv:
            self.hgv = self.hgv.contiguous()
        fallen = tri and not (self._dt_del > 0 or self._dt_rel > 0)      # Shell3.stable_dt_current
        self._T.append(self.hgv if hgv else self._start.x.contiguous() if fallen else torch.zeros(0, **f64))
        self._T.append(self.edmd)
        self._T.append(torch.zeros(0, **f64) if self._dt_f is None else self._dt_f.to(**f64).contiguous())   # Shell4._dt_section
        self._blk = _ext(dev).ShellBlock(self._T, self._params(extra))
        self._bind_viscosity()
        if getattr(self, 'hga', None) is not None:                                         # crashproof.explicit.s4r_hourglass
            self._blk.set_hourglass(self._khg, self.hga)
            self._T = self._T + [self._khg, self.hga]
        self._u_ref, self._u_ver = None, -1

    def _bind_viscosity(self):
        r"""Give the kernel the arrays of the bulk viscosity (:mod:`crashproof.explicit.shell_viscosity`), if the block has it"""
        if self._kbv is not None:
            bv = [self._kbv, self._qbv, self.evd]
            self._blk.set_viscosity(*bv)
            self._T = self._T + bv

    @property
    def isa(self):
        r"""CPU: instruction set of the loop over the points of a Johnson-Cook J2 section (``csrc/fex_shell_pts.h``): ``'avx512'``, ``'avx2'`` or
        ``'base'``, the best one of the processor, the same bits for each; ``'scalar'``: one point after the other, as CUDA (for tests; equal to
        round-off). To be set after ``setup``. ``'cuda'`` on the GPU."""
        return getattr(self._blk, 'isa', 'cuda')

    @isa.setter
    def isa(self, name):
        self._blk.isa = name

    def restored(self, solver):
        r"""After :func:`~crashproof.explicit.restart.load_restart`: the element time steps of the last
        :meth:`forces` call are evaluated again on the restored geometry"""
        self._u_ref, self._u_ver = None, -1

    def _params(self, extra=None):
        r"""Settings vector of the compiled block (layout in ``csrc/fex_shell_bind.h``); ``extra``
        (general instance) the offsets of :func:`crashproof.explicit.fused_solid._tab_buffer`"""
        fm = self.material if type(self.material) is FailureMaterial and extra is None else None
        m = _point_material(self.material)
        j2 = isinstance(m, J2JohnsonCookPlaneStress)
        lay = isinstance(m, LayeredSection)
        h = m.h if j2 else None
        if lay:   # section values of the time step, hourglass control and drilling
            G, A11 = m.E / (2. * (1. + m.nu)), m.E / (1. - m.nu * m.nu)
        else:
            G, A11 = m.G, m.A11
        aniso = type(m) is AnisotropicPlaneStress
        p = self._element_params() + [2 if lay else (1 if j2 or aniso else 0), m.E, m.nu, m.rho, G, A11]
        if j2:
            p += _hardening(h) + [m.iplas,
                  1 if m.return_map == 'radioss' else 0, m.maxit, m.tol]
        elif aniso:   # vp = 2: the block evaluates the element strain rate
            p += [0., 0., 1., m.h.eps_max, math.inf, 0., 1., 1, 2, 1, 0, m.maxit, m.tol]
        else:
            p += [0.] * 13
        pad = lambda t: list(t.cpu().numpy()) + [0.] * (MAXN - self.N)
        p += pad(self.zeta) + pad(self.wN) + pad(self.wM)
        p += [getattr(self, 'drilling', 0.)]
        zhu = bool(getattr(self, 'zhu', False))
        p += [(2 if self.drill_coupling == 'radioss' else 1) if zhu else 0, getattr(self, 'kdrill', 0.) if zhu else 0.]
        p += _layered_params(m) if lay else [0.] * (8 + MAXN + MAXPLY * NPLYPAR)
        p += _fail_params(fm) if fm is not None else [0.] * NFAILP
        p += _general_params(self.material, extra) if extra is not None else [0.] * NSMAT
        # time-step options (Shell4._setup_dt_options): deletion threshold, damaged moduli, floor,
        # per-element deletion ratio
        p += [self._dt_del, 1 if (self.dt_damaged and lay) else 0, 0. if isinstance(self, (Shell3, Shell4FI)) else self._dmg_floor(),
              self._dt_rel]
        return [float(x) for x in p]

    def _element_params(self):
        r"""Settings 0 to 17 of the four-node blocks: element, options, hourglass, wave speed"""
        rot = {'none': 0, 'full': 1, 'normal': 2, 'radioss': 3}[self.rotation_correction]
        return [1 if self._qeph else 0, self.ne, self.N, int(getattr(self.material, 'nsv', 0)), self.ishell,
             0 if self.frame == 'bisector' else 1, rot, 0 if self.hg_energy == 'trapezoid' else 1,
             1 if self.ithick else 0, 1 if getattr(self, 'projection', False) else 0,
             self.hm, self.hf, self.hr, self.kshear, getattr(self, 'dn', 1. if getattr(self, 'rotary', 'area') == 'scaled' else 0.), getattr(self, 'dm', 0.),
             self.wave_speed, getattr(self, 'dt_damping', 0.)]

    def forces(self, s, dt):
        r"""Internal forces and moments at the end of the increment, compiled (see the torch
        ``forces`` of the block): updates the block state in place and adds to ``s.fint``,
        ``s.mint``"""
        m = _point_material(self.material)
        alpha = m.h.alpha(dt) if isinstance(m, (J2JohnsonCookPlaneStress, AnisotropicPlaneStress)) else 1.
        u = s.u.contiguous()
        self._blk.forces(s.X0.contiguous(), u, s.v.contiguous(), s.w.contiguous(), s.fint, s.mint,
                         float(dt), float(alpha))
        self._u_ref, self._u_ver = weakref.ref(s.u), s.u._version

    def _alpha_t(self, dt):
        r"""Strain-rate filter coefficient of the material for a device increment ``dt`` (as
        ``material.h.alpha``, on the device)"""
        m = _point_material(self.material)
        if isinstance(m, (J2JohnsonCookPlaneStress, AnisotropicPlaneStress)):
            h = m.h
            if not ((h.c == 0. and type(h) is not SwiftVoceHardening) or math.isinf(h.fcut)):
                return torch.clamp(2. * math.pi * h.fcut * dt, max=1.)
        return torch.ones_like(dt)

    def forces_dev(self, s, dt):
        r""":meth:`forces` with the increment ``dt`` a device scalar (device-time mode of the
        solver; no synchronisation), or one increment per design in a block of a batch"""
        dtv = torch.stack([dt, self._alpha_t(dt)], -1)
        u = s.u.contiguous()
        self._blk.forces_dev(s.X0.contiguous(), u, s.v.contiguous(), s.w.contiguous(), s.fint, s.mint, dtv)
        self._u_ref, self._u_ver = weakref.ref(s.u), s.u._version

    def _stable_dt_compiled(self, solver):
        r"""Element time steps on the current geometry (before the safety factor); `+\infty` for
        deleted elements. Reuses the values of the last :meth:`forces` call when ``solver.u`` is
        the same tensor, unchanged since."""
        u = solver.u
        ref = self._u_ref() if self._u_ref is not None else None
        if not (u is ref and u._version == self._u_ver):
            self._blk.dt(solver.X0.contiguous(), u.contiguous())
            self._u_ref, self._u_ver = weakref.ref(u), u._version
        return self.dte


def _ply_params(m):
    r"""Settings of one ply material (layout in ``csrc/fex_shell_bind.h``)"""
    if type(m) is CCF3DPlaneStress:   # type 3: the 23 PROPS (entries 67-89), the rest unused
        p = [3, m.nsv] + [0.] * 65 + [float(v) for v in m.props[:23]]
        assert len(p) == NPLYPAR
        return p
    if type(m) is ElasticPlaneStress:   # isotropic: the elastic ply with equal moduli
        m = OrthotropicPlaneStress(m.E, m.E, m.nu, m.G, m.rho)
    Q = m.Q
    kind = {OrthotropicPlaneStress: 0, TsaiWuCompSh: 1, PlyDamage: 2}[type(m)]
    p = [kind, int(getattr(m, 'nsv', 0)), m.E1, m.E2, m.nu12, m.nu21,
         m.G12, Q[0, 0], Q[0, 1], Q[1, 1], Q[2, 2], m.nu13, m.nu23]
    if type(m) is TsaiWuCompSh:
        crf = [m.ef[i] - m.et[i] for i in range(2)]
        p += [m.F1, m.F2, m.F11, m.F22, m.F44, m.F12, m.b, m.n, m.fmax, m.wpref, m.wpmax, m.c, m.eps_rate0,
              m.fcut, m.dmax, m.et[0], m.et[1], m.em[0], m.em[1], m.ef[0], m.ef[1], crf[0], crf[1], m.ioff,
              m.icc]
    else:
        p += [0.] * 14 + [m.dmax if kind == 2 else 0.] + [0.] * 10
    p += _ply_damage_params(m) if kind == 2 else [0.] * 28
    p += [1 if kind == 2 and m.failure == 'fibre+matrix' else 0]
    p += [0.] * 23
    assert len(p) == NPLYPAR
    return p


def _ply_damage_params(m):
    r"""Settings of a :class:`PlyDamage` ply (entries 38-65 of a ply material; 66 is the failure rule, layout in
    ``csrc/fex_shell_bind.h``); the constants are the Python floats of the torch expressions
    (:meth:`HashinCriterion.exposure`, :meth:`PuckCriterion.iff_closed`), so both evaluate the
    same numbers"""
    c = m.criterion
    hashin = type(c) is HashinCriterion
    alpha = ST2 = kmc = ppt = ppc = pppc = RppA = tau21c = kA = cC = c2 = 0.
    if hashin:
        alpha, ST2, kmc = c.alpha, 2. * c.ST, (c.YC / (2. * c.ST)) ** 2 - 1.
    else:
        R, Rp = c.SL, c.YT
        ppt, ppc, pppc, RppA, tau21c = c.p_pl_t, c.p_pl_c, c.p_pp_c, c.RppA, c.tau21c
        kA = 1. - c.p_pl_t * Rp / R
        cC = 2. * (1. + c.p_pp_c) * R
        c2 = 2. * (1. + c.p_pp_c)
    p = [0 if hashin else 1, 1 if m.shear == 'tensor' else 0, 1 if max(m.eta) > 0 else 0,
         c.XT, c.XC, c.YT, c.YC, c.SL, alpha, ST2, kmc, ppt, ppc, pppc, RppA, tau21c, kA, cC, c2,
         float(c.alpha_ft)]
    return p + list(m.Gc) + list(m.eta)


def _fail_params(fm):
    r"""Settings of a :class:`FailureMaterial` with :class:`FLDFailure` criteria (layout in
    ``csrc/fex_shell_bind.h``; the curves go to the element tensor ``fld`` in the order of the
    criteria, abscissae then ordinates)"""
    p = [1, fm.k0, fm.i_eps, fm.i_lc, 1 if fm.charlen_current else 0, len(fm.criteria)]
    off = 0
    for c, i in zip(fm.criteria, fm.i_crit):
        n = int(c.x.numel())
        p += [i, c.ifail_sh, FailureMaterial._pthk_eff(c.pthk, fm.p_thick_fail), n, off]
        off += 2 * n
    p += [0.] * (5 * (MAXFLD - len(fm.criteria)))
    p += [float(x) for x in fm.w] + [0.] * (MAXN - len(fm.w))
    return p


def _layered_params(sec):
    r"""Settings of a layered section: deletion rule, ply material of each point, ply materials
    (layout in ``csrc/fex_shell_bind.h``; the rules of :meth:`LayeredSection.delete_flag`)"""
    groups = sec._groups
    N = sec.N
    grp = np.zeros(N, int)
    for j, (m, slots) in enumerate(groups):
        grp[slots] = j
    nfc, nf, io, thr = 0, 0, 0, 0.
    if len(groups) == 1 and hasattr(groups[0][0], 'element_failed'):
        m = groups[0][0]
        rule = 2
        nf = N - 1 if m.ratio < 0 else N - int(round(N * (1. - m.ratio)))
        io = m.ioff if m.ioff >= 0 else -(m.ioff + 1)
    elif sec.p_thick_fail >= 0:
        rule = 0
        thr = sec.p_thick_fail * float(sec.wN.sum()) - 1e-12
    else:
        rule = 1
        nfc = math.ceil(-sec.p_thick_fail * N - 1e-9)
    epsd = any(type(m) is TsaiWuCompSh and m.c != 0. for m, _ in groups)
    p = [len(groups), rule, nfc, nf, io, 1 if epsd else 0, thr, 1 if sec.erosion == 'immediate' else 0]
    p += list(grp) + [0] * (MAXN - N)
    for m, _ in groups:
        p += _ply_params(m)
    p += [0.] * (NPLYPAR * (MAXPLY - len(groups)))
    return p


def _hardening(h):
    r"""a, b, n, eps_max, sig_max, c, eps_dot0, icc, vp of the hardening (tabulated: eps_max and vp)"""
    if isinstance(h, TabulatedHardening):
        return [h.a, 0., 1., h.eps_max, math.inf, 0., 1., 1, h.vp]
    if type(h) in (SwiftHardening, SwiftVoceHardening):   # in the entries of AnMat
        return [h.a, 0., 1., h.eps_max, math.inf, 0., 1., 1, h.vp]
    return [h.a, h.b, h.n, h.eps_max, h.sig_max, h.c, h.eps_dot0, h.icc, h.vp]


def _general_params(mat, extra):
    r"""Settings of the general instance (``LAY = 4``, ``ShellMat``; layout in
    ``csrc/fex_shell_bind.h``): element length and removal, tension failure strains, deletion
    parameters and weights of the FailureMaterial, then the hardening and the extension (heating,
    failure criteria) in the layout of the solid blocks"""
    fm = mat if type(mat) is FailureMaterial else None
    m = _point_material(mat)
    h, tabh = m.h, isinstance(m.h, TabulatedHardening)
    p = [1, 1 if fm is not None and fm.charlen_source != 'timestep' else 0,
         1 if getattr(mat, 'erosion', 'progressive') == 'immediate' else 0]
    p += [1, m.eps_t1, m.eps_t2, m.eps_f] if getattr(m, 'tension', False) else [0, 0., 0., 0.]
    crit = fm.criteria if fm is not None else []
    p += [FailureMaterial._pthk_eff(c.pthk, fm.p_thick_fail) for c in crit] + [0.] * (_fs.MAXCRIT - len(crit))
    w = [float(x) for x in fm.w] if fm is not None else []
    p += w + [0.] * (MAXN - len(w))
    nrate, rates, off = extra[:3]
    p += [1, m.E, m.nu, m.rho, m.G, 0., 0., m.wave_modulus, 0, 0, m.maxit, m.tol, 1 if tabh else 0] + _hardening(h)
    p += [nrate, 1 if tabh and h.log_interp else 0] + rates + off
    p += _fs._ext_params(mat, extra, ('volume', 'timestep', 'area'))
    p += [1] + _aniso_params(m) if type(m) is AnisotropicPlaneStress else [0.] * (1 + NANMAT)
    assert len(p) == NSMAT
    return p


def _aniso_params(m):
    r"""Settings of an :class:`AnisotropicPlaneStress` (``AnMat``, ``csrc/fex_shell_an.h``): the yield
    functions of Barlat (1989) and Yld2000-2d in the common form `2\bar\sigma^m = c_a\,\mathrm{pair}(c,
    u_a) + c_b (4 u_b)^{m/2}` with `c` linear and `u_a`, `u_b` sums of two squares in the stress"""
    Y, h = m.yld, m.h
    hill = type(Y) is HillYield
    gen = not hill or m.return_map == 'general'
    tens = not (math.isinf(m.eps_t) or math.isinf(m.eps_m))
    p = [0 if hill else 1, 1 if gen else 0, {SwiftHardening: 1, SwiftVoceHardening: 2}.get(type(h), 0),
         1 if type(h) is JohnsonCookHardening else 0,
         ('element', 'principal', 'max_component', 'plastic').index(m.rate), 1 if tens else 0, m.maxit,
         m.eps_t if tens else 0., m.eps_m if tens else 0., m.ce, m.e_inf / m.E, h.eps_max, m.tol]
    if hill:
        p += [Y.A11, Y.A22, Y.A1122, Y.A12] + m._B.reshape(-1).tolist() + m._Binv.reshape(-1).tolist() \
            + m._lam.tolist() + [2., 0., 0., 0., 0.] + [0.] * 9
    else:
        p += [0.] * 25
        if type(Y) is Barlat89Yield:
            e, w = Y.m, [0.5, -0.5 * Y.h, Y.p]
            p += [e, Y.a, Y.c, 0.5, 0.5 * Y.h] + w + w
        else:
            e, L1, L2 = Y.a, Y.L1, Y.L2
            w = lambda L: [0.5 * (L[0] - L[2]), 0.5 * (L[1] - L[3]), L[4]]
            p += [e, 1., 1., 1.5 * (L2[0] + L2[2]), 1.5 * (L2[1] + L2[3])] + w(L2) + w(L1)
        p += [_binom(e, k) for k in (2, 4, 6)]
    p += [Y.rho_max() if gen else 0.]
    if type(h) is SwiftHardening:
        q = [h.A, h.eps0, h.n, h.sig_max, h.m, h.eps_dot0]
    elif type(h) is SwiftVoceHardening:
        q = [h.al, h.A, h.eps0, h.n, h.K0, h.Q, h.beta] + ([1, 1. / h.ps, h.cs] if h.c else [0., 1., 1.])
    else:
        q = []
    p += q + [0.] * (10 - len(q))
    assert len(p) == NANMAT
    return p


class FusedShell4(_FusedShellMixin, Shell4):
    r""":class:`~crashproof.explicit.shell4.Shell4` with compiled ``forces`` (same parameters)"""

    stable_dt_current = _FusedShellMixin._stable_dt_compiled


class FusedShellQEPH(_FusedShellMixin, ShellQEPH):
    r""":class:`~crashproof.explicit.shell4.ShellQEPH` with compiled ``forces`` (same parameters)"""

    stable_dt_current = _FusedShellMixin._stable_dt_compiled


class FusedShell3(_FusedShellMixin, Shell3):
    r""":class:`~crashproof.explicit.shell3.Shell3` with compiled ``forces`` (same parameters)

    The time steps are evaluated with the forces, as in the other compiled shells.
    """
    stable_dt_current = _FusedShellMixin._stable_dt_compiled

    def setup(self, solver):
        self.__dict__.pop('_dt0', None)
        super().setup(solver)
        self.__dict__.pop('stable_dt_current', None)            # torch: _stable_dt_current_opt

    def stable_dt(self):
        r"""As :meth:`Shell3.stable_dt <crashproof.explicit.shell3.Shell3.stable_dt>` (constant over the
        run: evaluated once per ``setup``)"""
        if '_dt0' not in self.__dict__:
            self._dt0 = Shell3.stable_dt(self)
        return self._dt0.clone()

    def _element_params(self):
        r"""Settings 0 to 17: element, options, frequency ratio of the equilateral triangle"""
        return [2, self.ne, self.N, int(getattr(self.material, 'nsv', 0)), self.ish3n,
                0 if self.lumping == 'angle' else 1, 0, 0, 1 if self.ithick else 0, 0, 0., 0., 0., self.kshear,
                self._req, 0., self.wave_speed, 0.]


class FusedShell4FI(_FusedShellMixin, Shell4FI):
    r""":class:`~crashproof.explicit.shell4fi.Shell4FI` with compiled ``forces`` (same parameters)

    Attributes
    ----------
    isa : str
        CPU: instruction set of the loops, ``'avx512'``, ``'avx2'`` or ``'base'``; the best one of the processor.
        The results are the same, bit for bit. ``'scalar'``: one element at a time, the instance of the kernel that
        CUDA compiles (for tests; equal to round-off). To be set after ``setup``. ``'cuda'`` on the GPU.

    Notes
    -----
    Kernel ``csrc/fex_shell_fi.h``, an extension module of its own. On the CPU it takes as many elements at a time as
    the vector registers hold (see *Fully integrated shell* in :mod:`crashproof.explicit.fused_shell`).
    ``_Mel`` is the tensor ``Mg``, and ``_Nel`` is ``Ng`` when ``dn = 0`` (equal values, stored once).
    """
    stable_dt_current = _FusedShellMixin._stable_dt_compiled

    def _bind(self, solver):
        dev, ne = solver.dev, self.ne
        f64 = dict(dtype=torch.float64, device=dev)
        none = torch.zeros(0, **f64)
        conn = self.conn.reshape(-1)
        order = np.argsort(conn, kind='stable')         # rows 4 e + a of each node, increasing
        nodes, counts = np.unique(conn, return_counts=True)
        nptr = np.concatenate(([0], np.cumsum(counts)))
        i32 = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.int32, device=dev)
        self.fe = torch.zeros(ne, 4, 6, **f64)
        self.dte = torch.full((ne,), math.inf, **f64)
        for name in ('thk', 'sig', 'sv', 'off', 'tau', 'Nres', 'Mres', 'Qres', 'eint', 'ehg', 'edis', 'Ng', 'Mg', 'Qg',
                     '_Nel', 'edamp', 'taud', 'edrill'):
            setattr(self, name, getattr(self, name).contiguous())
        self._Mel = self.Mg
        if self.dn == 0.:
            self._Nel = self.Ng
        tab, extra = none, None
        if _general(self.material) or type(self.material) is FailureMaterial:
            tab, extra = _fs._tab_buffer(self.material, dev)
        z = torch.zeros(ne, **f64)
        self._T = [i32(self.conn), i32(nodes), i32(nptr), i32(order), self.thk, self.sig, self.sv, self.off, self.active,
                   self.tau, self.Nres, self.Mres, self.Qres, none, self.eint, self.ehg, self.edis,
                   self._dte0.contiguous() if self._dt_rel > 0 else z, self.fe, self.dte, none, self.edrill] + [none] * 4 \
            + [none if self._kdr is None else self._kdr.contiguous()] \
            + [tab, none, z, none if self._dt_f is None else self._dt_f.to(**f64).contiguous()]
        h = getattr(_point_material(self.material), 'h', None)
        if self.s4 is not None:
            self.s4 = self.s4.contiguous()
        state = [self.Ng, self.Mg, self.Qg, self._Nel, self.edamp, self.taud, none if self.s4 is None else self.s4]
        nofilter = h is None or h.c == 0. or math.isinf(h.fcut)               # JohnsonCookHardening.alpha
        self._blk = load_ext('shell4fi_' + ('cuda' if dev.type == 'cuda' else 'cpu')).ShellBlock(
            self._T, self._params(extra) + [1. if nofilter else 0.], state)
        self._T = self._T + state                       # all bound tensors: a restart copies into them
        self._bind_viscosity()
        self._u_ref, self._u_ver = None, -1

    @property
    def isa(self):
        r"""Instruction set of the loops (see the Attributes of the class)"""
        return self._blk.isa

    @isa.setter
    def isa(self, name):
        self._blk.isa = name

    def _element_params(self):
        r"""Settings 0 to 17: element, options, damping, wave speed (layout in ``csrc/fex_shell_fi.h``)"""
        return [3, self.ne, self.N, int(getattr(self.material, 'nsv', 0)), ('membrane', 'both', 'full').index(self.inplane_shear),
                0 if self.gauss_axes == 'element' else 1, 1 if self.rotation_correction == 'full' else 0, 0,
                1 if self.ithick else 0, 0 if self.shear_sampling == 'centre' else 1, 1. if self.shear_field == 'centre' else 0., 0., 0., self.kshear, self.dn, 0.,
                self.wave_speed, 0.]


def fuse_model(model, strict=False, solids=True, report=None, lines=True):
    r"""Switch the shell blocks of a model to their compiled versions, in place, and (with
    ``solids``) the solid blocks (:func:`crashproof.explicit.fused_solid.fuse_solids`) and (with
    ``lines``) the trusses, beams and springs (:func:`crashproof.explicit.fused_line.fuse_lines`); the gravity and the fixed step
    of a deck (:func:`crashproof.explicit.fused_gravity.fuse_loads`) and the springs of nodes tied twice
    (:func:`crashproof.explicit.fused_tie_penalty.fuse_penalties`) always

    Parameters
    ----------
    model : CrashModel
        Model, before the solver is created.
    strict : bool, optional
        Raise for a :class:`Shell4`, :class:`ShellQEPH`, :class:`Shell3` or :class:`Shell4FI` block (and, with
        ``solids``, a block of the types of :func:`~crashproof.explicit.fused_solid.fuse_solids`; with
        ``lines``, a truss, beam or spring of :func:`~crashproof.explicit.fused_line.fuse_lines`) without a
        compiled version. Default ``False``: such blocks stay in torch.
    solids : bool, optional
        Also switch the solid and cohesive blocks
        (:func:`~crashproof.explicit.fused_solid.fuse_solids`). Default ``True``.
    report : list, optional
        When given, receives one ``(index, class name, reason)`` per block that stays in torch.
    lines : bool, optional
        Also switch the trusses, beams and springs (:func:`~crashproof.explicit.fused_line.fuse_lines`). Default
        ``True``.

    Returns
    -------
    int
        Number of blocks switched.
    """
    n = 0
    kept = {}
    for i, b in enumerate(model.blocks):
        if type(b) in _BLOCKS:
            if supported(b):
                b.__class__ = {Shell4: FusedShell4, ShellQEPH: FusedShellQEPH, Shell3: FusedShell3,
                               Shell4FI: FusedShell4FI}[type(b)]
                n += 1
            elif strict:
                raise NotImplementedError('block %d: %s' % (i, why_not(b)))
            else:
                kept[i] = (i, type(b).__name__, why_not(b))
    if lines:
        from .fused_line import fuse_lines
        nl, kl = fuse_lines(model, strict=strict)
        n += nl
        kept.update((k[0], k) for k in kl)
    else:
        from .fused_line import _FUSED
        kept.update((i, (i, type(b).__name__, 'not compiled (lines=False)'))
                    for i, b in enumerate(model.blocks) if type(b) in _FUSED)
    from .fused_gravity import fuse_loads
    nl, kl = fuse_loads(model, strict=strict)
    n += nl
    kept.update((k[0], k) for k in kl)
    from .fused_tie_penalty import fuse_penalties
    n += fuse_penalties(model)
    if solids:
        from .fused_solid import fuse_solids
        ns, ks = fuse_solids(model, strict=strict)
        n += ns
        for i, name, why in ks:
            kept.setdefault(i, (i, name, why))
    else:
        for i, b in enumerate(model.blocks):
            if not type(b).__name__.startswith('Fused'):
                kept.setdefault(i, (i, type(b).__name__, 'not compiled (solids=False)'))
    if report is not None:
        report.extend(kept[i] for i in sorted(kept))
    return n
