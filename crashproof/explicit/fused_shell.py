r"""
Compiled shell blocks (:mod:`crashproof.explicit.fused_shell`)
============================================================

:class:`FusedShell4` and :class:`FusedShellQEPH` are :class:`~crashproof.explicit.shell4.Shell4`
and :class:`~crashproof.explicit.shell4.ShellQEPH` whose ``forces`` and ``stable_dt_current`` run
in a compiled extension (``csrc/fex_shell.h``, one thread per element, CPU with OpenMP or
CUDA) instead of vectorised torch. The solver (:class:`~crashproof.explicit.solver.CrashSolver`)
is unchanged: it calls ``block.forces(solver, dt)`` as for the torch blocks. The results equal
those of the torch blocks to round-off.

Each call runs two loops: the element loop updates the state of the block in place (``sig``,
``sv``, ``tau``, ``thk``, ``off``, ``active``, the resultants, the hourglass state, the
energies) and writes the nodal forces and moments of each element, in global axes, into its
own rows of ``fe`` (ne, 4, 6); the node loop then adds them to ``solver.fint`` and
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
:class:`~crashproof.explicit.ductile.DuctileDamage`, in any order (see *General failure*); thickness update, erosion, all options of the two blocks. Not supported:
other materials and ply materials (e.g. Puck with ``method='search'``, subclasses;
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
from .composite import CCF3DPlaneStress, LayeredSection, OrthotropicPlaneStress, TsaiWuCompSh
from . import fused_solid as _fs
from .failure import FailureMaterial, FLDFailure
from .ply_damage import HashinCriterion, PlyDamage, PuckCriterion
from .plane_stress import AdiabaticHeating, ElasticPlaneStress, J2JohnsonCookPlaneStress, JohnsonCookHardening
from .tabulated import TabulatedHardening, TabulatedJ2PlaneStress
from .shell4 import Shell4, ShellQEPH

__all__ = ['FusedShell4', 'FusedShellQEPH', 'fuse_model', 'supported', 'why_not']

MAXN = 32          # points through the thickness of the compiled block (csrc/fex_shell.h)
MAXN_RULE = 10     # thickness_rule (non-layered materials; 11-15 points run in the torch block)
MAXPLY = 4         # ply materials of a layered section
MAXSVL = 31        # state variables per point of a layered section
NPLYPAR = 90       # settings per ply material (layout in csrc/fex_shell_bind.h)
MAXFLD = 4         # FLD criteria of a FailureMaterial on a point material
NFAILP = 6 + 5 * MAXFLD + MAXN   # its settings (layout in csrc/fex_shell_bind.h)
NMATB = 24 + 2 * _fs.MAXRATE + 1   # hardening of the J2 materials of the general instance (fex_solid_ext.h)
NSMAT = 7 + _fs.MAXCRIT + MAXN + NMATB + _fs.NMATX   # all its settings (csrc/fex_shell_bind.h)

# attributes the compiled path reproduces (as fused_solid._KNOWN; ``last_yield`` is an output)
_J2PS = {'E', 'nu', 'rho', 'G', 'A11', 'wave_modulus', 'thermal', 'nsv', 'temperature_index', '_heat', 'h', 'iplas',
         'tol', 'maxit', 'return_map', 'last_yield', 'abaqus_name'}
_KNOWN = {J2JohnsonCookPlaneStress: _J2PS,
          TabulatedJ2PlaneStress: _J2PS | {'eps_t1', 'eps_t2', 'eps_f', 'tension'},
          FLDFailure: {'x', 'y', 'ifail_sh', 'pthk'}}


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
    if type(m) in (OrthotropicPlaneStress, TsaiWuCompSh, CCF3DPlaneStress):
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
    known = (OrthotropicPlaneStress, TsaiWuCompSh, CCF3DPlaneStress, PlyDamage)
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


def _fail_reason(block, mat):
    r"""Why a :class:`FailureMaterial` on a shell block stays in torch (``''``: compiled)"""
    if type(mat.material) not in (J2JohnsonCookPlaneStress, TabulatedJ2PlaneStress):
        return ('FailureMaterial around %s on a shell has no compiled version (the J2 materials with Johnson-Cook or '
                'tabulated hardening are)' % type(mat.material).__name__)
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
    kernel (``LAY = 4``): tabulated hardening, adiabatic heating, or a FailureMaterial other than
    1 to ``MAXFLD`` FLD criteria with progressive removal and the length of the time step (``LAY =
    3``)"""
    m = _point_material(mat)
    if type(m) is TabulatedJ2PlaneStress or getattr(m, 'thermal', None) is not None:
        return True
    return type(mat) is FailureMaterial and not (
        len(mat.criteria) <= MAXFLD and all(type(c) is FLDFailure for c in mat.criteria)
        and getattr(mat, 'erosion', 'progressive') != 'immediate' and mat.charlen_source == 'timestep')


def why_not(block):
    r"""Why ``block`` stays in torch under :func:`fuse_model` (``''`` if it is supported)

    Parameters
    ----------
    block : Shell4 or ShellQEPH

    Returns
    -------
    str
    """
    if type(block) not in (Shell4, ShellQEPH, FusedShell4, FusedShellQEPH):
        return 'block %s is not a Shell4 or ShellQEPH' % type(block).__name__
    mat = block.material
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
    if type(mat) not in (ElasticPlaneStress, J2JohnsonCookPlaneStress, TabulatedJ2PlaneStress):
        return 'material %s has no compiled shell version' % type(mat).__name__
    if hasattr(mat, 'zeta'):
        return 'material %s with its own points through the thickness' % type(mat).__name__
    if type(mat) is not ElasticPlaneStress:
        r = _j2_reason(mat)
        if r:
            return r
    if block.N > MAXN_RULE:
        return '%d points through the thickness (at most %d compiled for a point material)' % (block.N, MAXN_RULE)
    return ''


def supported(block):
    r"""``True`` if ``block`` is a :class:`Shell4` or :class:`ShellQEPH` (exactly, not a subclass)
    with a material the compiled block supports: :class:`ElasticPlaneStress`,
    :class:`J2JohnsonCookPlaneStress`, :class:`TabulatedJ2PlaneStress`, a :class:`FailureMaterial`
    around one of these J2 materials, or a :class:`LayeredSection` (exactly) of at most
    ``MAXN`` points and ``MAXPLY`` ply materials of the types :class:`OrthotropicPlaneStress`,
    :class:`TsaiWuCompSh` and :class:`PlyDamage` (exactly; see :func:`_ply_supported`)"""
    if type(block) not in (Shell4, ShellQEPH, FusedShell4, FusedShellQEPH):
        return False
    mat = block.material
    if type(mat) is LayeredSection:
        return _layered_supported(mat)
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
        self._estab = self.estab if self._qeph else torch.zeros(ne, **f64)
        hg = self.hgs if self._qeph else self.hgf
        conn = self.conn.reshape(-1)
        order = np.argsort(conn, kind='stable')         # rows 4 e + a of each node, increasing
        nodes, counts = np.unique(conn, return_counts=True)
        nptr = np.concatenate(([0], np.cumsum(counts)))
        i32 = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.int32, device=dev)
        self.fe = torch.zeros(ne, 4, 6, **f64)
        self.dte = torch.full((ne,), math.inf, **f64)
        for name in ('thk', 'sig', 'sv', 'off', 'tau', 'Nres', 'Mres', 'Qres', 'eint', 'ehg', 'edis', 'mdr',
                     'edrill', 'edmd'):
            setattr(self, name, getattr(self, name).contiguous())
        if self._qeph:
            self.hgd = self.hgd.contiguous()
        hgd = self.hgd if self._qeph else torch.zeros(ne, 7, **f64)
        if isinstance(self.material, LayeredSection):
            # the ply angles and the transverse shear stiffness of the torch section (bound to
            # this block in setup), so that both evaluate the same rotations
            c, sn = self.material._angles(ne, self.thk)
            lay = [c.contiguous(), sn.contiguous(), self.material.Gts.contiguous()]
        else:
            lay = [torch.zeros(0, **f64)] * 3
        self._T = [i32(self.conn), i32(nodes), i32(nptr), i32(order), self.thk, self.sig, self.sv, self.off,
                   self.active, self.tau, self.Nres, self.Mres, self.Qres, hg.contiguous(), self.eint, self.ehg,
                   self.edis, self._estab, self.fe, self.dte, self.mdr, self.edrill, hgd] + lay
        # drilling stiffness on the initial geometry (constant per element; empty: current)
        kdr = self.drilling_stiffness(self.A0).contiguous() \
            if self.drilling > 0. and self.drill_geometry == 'initial' else torch.zeros(0, **f64)
        self._T.append(kdr)
        fm = self.material
        extra = None
        if _general(fm):   # hardening curves and tables of the failure criteria
            tab, extra = _fs._tab_buffer(fm, dev)
            self._T.append(tab)
        else:              # FLD curves of a FailureMaterial: per criterion the abscissae, then the ordinates
            crv = [torch.cat([c.x.double(), c.y.double()]) for c in fm.criteria] if type(fm) is FailureMaterial else []
            self._T.append(torch.cat(crv).to(dev).contiguous() if crv else torch.zeros(0, **f64))
        # viscous hourglass forces of the last increment (hg_visc_energy 'trapezoid')
        if self.hg_visc_energy == 'trapezoid':
            self.hgv = self.hgv.contiguous()
        self._T.append(self.hgv if self.hg_visc_energy == 'trapezoid' else torch.zeros(0, **f64))
        self._T.append(self.edmd)
        self._blk = _ext(dev).ShellBlock(self._T, self._params(extra))
        self._u_ref, self._u_ver = None, -1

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
        rot = {'none': 0, 'full': 1, 'normal': 2, 'radioss': 3}[self.rotation_correction]
        p = [1 if self._qeph else 0, self.ne, self.N, int(getattr(self.material, 'nsv', 0)), self.ishell,
             0 if self.frame == 'bisector' else 1, rot, 0 if self.hg_energy == 'trapezoid' else 1,
             1 if self.ithick else 0, 1 if getattr(self, 'projection', False) else 0,
             self.hm, self.hf, self.hr, self.kshear, getattr(self, 'dn', 0.), getattr(self, 'dm', 0.),
             self.wave_speed, getattr(self, 'dt_damping', 0.),
             2 if lay else (1 if j2 else 0), m.E, m.nu, m.rho, G, A11]
        if j2:
            p += _hardening(h) + [m.iplas,
                  1 if m.return_map == 'radioss' else 0, m.maxit, m.tol]
        else:
            p += [0.] * 13
        pad = lambda t: list(t.cpu().numpy()) + [0.] * (MAXN - self.N)
        p += pad(self.zeta) + pad(self.wN) + pad(self.wM)
        p += [self.drilling]
        zhu = bool(getattr(self, 'zhu', False))
        p += [(2 if self.drill_coupling == 'radioss' else 1) if zhu else 0, getattr(self, 'kdrill', 0.) if zhu else 0.]
        p += _layered_params(m) if lay else [0.] * (8 + MAXN + MAXPLY * NPLYPAR)
        p += _fail_params(fm) if fm is not None else [0.] * NFAILP
        p += _general_params(self.material, extra) if extra is not None else [0.] * NSMAT
        # time-step options (Shell4._setup_dt_options): deletion threshold, damaged moduli, floor,
        # per-element deletion ratio
        p += [self._dt_del, 1 if (self.dt_damaged and lay) else 0, self._dmg_floor(), self._dt_rel]
        return [float(x) for x in p]

    def forces(self, s, dt):
        r"""Internal forces and moments at the end of the increment, compiled (see the torch
        ``forces`` of the block): updates the block state in place and adds to ``s.fint``,
        ``s.mint``"""
        m = _point_material(self.material)
        alpha = m.h.alpha(dt) if isinstance(m, J2JohnsonCookPlaneStress) else 1.
        u = s.u.contiguous()
        self._blk.forces(s.X0.contiguous(), u, s.v.contiguous(), s.w.contiguous(), s.fint, s.mint,
                         float(dt), float(alpha))
        self._u_ref, self._u_ver = weakref.ref(s.u), s.u._version

    def _alpha_t(self, dt):
        r"""Strain-rate filter coefficient of the material for a device increment ``dt`` (as
        ``material.h.alpha``, on the device)"""
        m = _point_material(self.material)
        if isinstance(m, J2JohnsonCookPlaneStress):
            h = m.h
            if not (h.c == 0. or math.isinf(h.fcut)):
                return torch.clamp(2. * math.pi * h.fcut * dt, max=1.)
        return torch.ones_like(dt)

    def forces_dev(self, s, dt):
        r""":meth:`forces` with the increment ``dt`` a device scalar (device-time mode of the
        solver; no synchronisation)"""
        dtv = torch.stack([dt, self._alpha_t(dt)])
        u = s.u.contiguous()
        self._blk.forces_dev(s.X0.contiguous(), u, s.v.contiguous(), s.w.contiguous(), s.fint, s.mint, dtv)
        self._u_ref, self._u_ver = weakref.ref(s.u), s.u._version

    def stable_dt_current(self, solver):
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
    if type(h) is TabulatedHardening:
        return [h.a, 0., 1., h.eps_max, math.inf, 0., 1., 1, h.vp]
    return [h.a, h.b, h.n, h.eps_max, h.sig_max, h.c, h.eps_dot0, h.icc, h.vp]


def _general_params(mat, extra):
    r"""Settings of the general instance (``LAY = 4``, ``ShellMat``; layout in
    ``csrc/fex_shell_bind.h``): element length and removal, tension failure strains, deletion
    parameters and weights of the FailureMaterial, then the hardening and the extension (heating,
    failure criteria) in the layout of the solid blocks"""
    fm = mat if type(mat) is FailureMaterial else None
    m = _point_material(mat)
    h, tabh = m.h, type(m.h) is TabulatedHardening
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
    assert len(p) == NSMAT
    return p


class FusedShell4(_FusedShellMixin, Shell4):
    r""":class:`~crashproof.explicit.shell4.Shell4` with compiled ``forces`` (same parameters)"""


class FusedShellQEPH(_FusedShellMixin, ShellQEPH):
    r""":class:`~crashproof.explicit.shell4.ShellQEPH` with compiled ``forces`` (same parameters)"""


def fuse_model(model, strict=False, solids=True, report=None):
    r"""Switch the shell blocks of a model to their compiled versions, in place, and (with
    ``solids``) the solid blocks (:func:`crashproof.explicit.fused_solid.fuse_solids`)

    Parameters
    ----------
    model : CrashModel
        Model, before the solver is created.
    strict : bool, optional
        Raise for a :class:`Shell4` / :class:`ShellQEPH` (and, with ``solids``, a
        :class:`~crashproof.explicit.hex8r.Hex8R` / :class:`~crashproof.explicit.cohesive.Cohesive8`)
        block with an unsupported material. Default ``False``: such blocks stay in torch.
    solids : bool, optional
        Also switch the :class:`~crashproof.explicit.hex8r.Hex8R` and
        :class:`~crashproof.explicit.cohesive.Cohesive8` blocks. Default ``True``.
    report : list, optional
        When given, receives one ``(index, class name, reason)`` per block that stays in torch.

    Returns
    -------
    int
        Number of blocks switched.
    """
    n = 0
    kept = {}
    for i, b in enumerate(model.blocks):
        if type(b) in (Shell4, ShellQEPH):
            if supported(b):
                b.__class__ = FusedShellQEPH if type(b) is ShellQEPH else FusedShell4
                n += 1
            elif strict:
                raise NotImplementedError('block %d: %s' % (i, why_not(b)))
            else:
                kept[i] = (i, type(b).__name__, why_not(b))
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
