r"""
Compiled solid blocks (:mod:`crashproof.explicit.fused_solid`)
============================================================

:class:`FusedHex8R`, :class:`FusedTShell8`, :class:`FusedTet4` and :class:`FusedCohesive8` are
:class:`~crashproof.explicit.hex8r.Hex8R`, :class:`~crashproof.explicit.tshell.TShell8`,
:class:`~crashproof.explicit.tetpenta.Tet4` and :class:`~crashproof.explicit.cohesive.Cohesive8`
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

* :class:`~crashproof.explicit.hex8r.Hex8R` (exactly, not a subclass such as
  :class:`~crashproof.explicit.foam.Hex8RAxes`), all options of the block: hourglass control
  ``'viscous'``, ``'stiffness'``, ``'physical'`` (with ``icpre``) and ``'none'``; stress update
  ``'corotational'`` and ``'jaumann'``; gradients ``'fb'`` and ``'centre'``; both bulk-viscosity
  forms and both characteristic lengths; ``hg_plastic`` and ``hg_min``; the time step on the
  current geometry (``time_step``); erosion by the material flag and by inversion; the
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
* :class:`~crashproof.explicit.tetpenta.Tet4` (exactly) with ``pressure = 'element'``, both
  stress updates and bulk-viscosity forms, erosion; the same materials as Hex8R.
* :class:`~crashproof.explicit.cohesive.Cohesive8` (exactly) with
  :class:`~crashproof.explicit.cohesive.BilinearTractionSeparation` (QUADS initiation, BK or
  power-law mixed mode): damage, ``ndel``, ``area`` ``'current'`` / ``'initial'``,
  ``frame_terms``, the energies ``eint`` and ``ese`` (``edis = eint - ese``, ``ALLDMD``), the
  time step on the current geometry with the model masses.

Not supported (the blocks stay in torch, :func:`fuse_model` reports them): failure criteria
wrapped around the material (:class:`~crashproof.explicit.failure.FailureMaterial`), other
solid materials (foams, honeycomb, orthotropic and ccf3d solids, hyperelastic), materials or
hardening laws with attributes the compiled path does not know (e.g. options added later), the
average nodal pressure of :class:`~crashproof.explicit.tetpenta.Tet4` (``pressure = 'nodal'``:
a node average between two element passes), :class:`~crashproof.explicit.tetpenta.Tet10M` and
:class:`~crashproof.explicit.tetpenta.Penta6`, other traction-separation laws.

Notes
-----
The compiled kernels are line-by-line ports of the torch blocks, with the operations in the
same order; the remaining differences are the order of the sums inside torch ``einsum``/``bmm``
and the solve of the Jaumann rotation increment (LU in torch, the adjugate here), which give
differences of order `10^{-16}` per increment. The torch block reassigns its state attributes
at every increment; the compiled block updates the same tensors in place (``sig``,
``sig_loc``, ``sv``, ``hgs``, ``eint``, ``ehg``, ``evd``, ``edis``, ``V``, ``active`` of
Hex8R, and ``failed_pts`` of TShell8 and Tet4 (with ``_dp``); ``delta``, ``trac``, ``kappa``, ``D``, ``failed``, ``active``, ``eint``, ``ese`` and
``S`` of Cohesive8), so states can be read and compared in the same way.

The extension is compiled on first use with ``torch.utils.cpp_extension.load`` and cached in
``$FEX_BUILD_DIR/solid_cpu`` or ``solid_cuda`` (default ``~/.cache/crashproof_build``);
``TORCH_CUDA_ARCH_LIST`` defaults to ``8.0`` and ``FEX_NOFMAD`` adds ``-fmad=false``, as in
:mod:`crashproof.explicit.fused_shell`.

References
----------
The formulations are those of the torch blocks; see :class:`~crashproof.explicit.hex8r.Hex8R`,
:class:`~crashproof.explicit.cohesive.Cohesive8` and
:class:`~crashproof.explicit.cohesive.BilinearTractionSeparation` for the references.
"""
import math
import os
import shutil

import numpy as np
import torch
from torch.utils.cpp_extension import load

from .cohesive import BilinearTractionSeparation, Cohesive8
from .hex8r import ElasticSolid, Hex8R
from .tshell import TShell8
from .tetpenta import Tet4
from .plane_stress import JohnsonCookHardening
from .solid_materials import J2JohnsonCookSolid
from .tabulated import TabulatedHardening, TabulatedJ2Solid

__all__ = ['FusedHex8R', 'FusedCohesive8', 'FusedTShell8', 'FusedTet4', 'fuse_solids', 'supported', 'why_not']

CSRC = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'csrc')
MAXRATE = 16       # curves of a tabulated hardening (csrc/fex_solid.h)
MAXNT = 9          # points through the thickness of TShell8
_EXT = {}

# attributes of the material and hardening classes that the compiled path reproduces; an
# object with any other attribute (an option added later) stays in torch
_KNOWN = {
    ElasticSolid: {'E', 'nu', 'rho', 'G', 'K', 'lam', 'wave_modulus'},
    J2JohnsonCookSolid: {'E', 'nu', 'rho', 'G', 'K', 'wave_modulus', 'h', 'pressure', 'rm', 'tol', 'maxit',
                         'thermal'},
    TabulatedJ2Solid: {'E', 'nu', 'rho', 'G', 'K', 'wave_modulus', 'h', 'pressure', 'rm', 'tol', 'maxit',
                       'thermal'},
    # m, t_melt, t_ref act only through the material's ``thermal`` (checked in _material_reason)
    JohnsonCookHardening: {'a', 'b', 'n', 'eps_max', 'sig_max', 'c', 'eps_dot0', 'icc', 'vp', 'fcut',
                           'm', 't_melt', 't_ref'},
    TabulatedHardening: {'curves', 'rates', 'scales', 'nrate', 'eps_max', 'fcut', 'vp', 'log_interp', 'a',
                         'c', '_fac', '_dev', '_xs', '_ys', '_r'},
    BilinearTractionSeparation: {'EN', 'ES', 'TN', 'TS', 'GIC', 'GIIC', 'mixed', 'eta', 'alpha', 'd0n',
                                 'd0s'},
}


def _ext(device):
    r"""Compiled extension module (classes ``HexBlock``, ``CohBlock``) for a device type, built
    on first use

    Parameters
    ----------
    device : torch.device
        ``'cuda'`` selects the CUDA module, anything else the CPU one.

    Returns
    -------
    module
    """
    kind = 'cuda' if device.type == 'cuda' else 'cpu'
    if kind in _EXT:
        return _EXT[kind]
    build = os.environ.get('FEX_BUILD_DIR', os.path.join(os.path.expanduser('~'), '.cache', 'crashproof_build'))
    build = os.path.join(build, 'solid_' + kind)
    os.makedirs(build, exist_ok=True)
    if 'CXX' not in os.environ:
        gxx = shutil.which('x86_64-conda-linux-gnu-g++')
        if gxx:
            os.environ['CXX'] = gxx
    flags = ['-O3', '-std=c++17']
    if kind == 'cpu':
        mod = load(name='fex_solid_cpu', sources=[os.path.join(CSRC, 'fex_solid_cpu.cpp')],
                   extra_cflags=flags + ['-fopenmp'], extra_ldflags=['-fopenmp'], extra_include_paths=[CSRC],
                   build_directory=build, verbose=False)
    else:
        os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '8.0')
        cuflags = ['-O3', '-std=c++17', '-arch=sm_80', '-lineinfo']
        if os.environ.get('FEX_NOFMAD'):
            cuflags.append('-fmad=false')
        mod = load(name='fex_solid_cuda', sources=[os.path.join(CSRC, 'fex_solid_cuda.cu')],
                   extra_cflags=flags, extra_cuda_cflags=cuflags, extra_include_paths=[CSRC],
                   build_directory=build, verbose=False)
    _EXT[kind] = mod
    return mod


def _unknown(obj):
    r"""Attributes of ``obj`` that the compiled path does not know (empty set: all known)"""
    return set(vars(obj)) - _KNOWN[type(obj)]


def _material_reason(mat):
    r"""Reason why the solid material ``mat`` has no compiled version, ``''`` if it has"""
    if type(mat) not in (ElasticSolid, J2JohnsonCookSolid, TabulatedJ2Solid):
        return 'material %s has no compiled version' % type(mat).__name__
    if getattr(mat, 'thermal', None) is not None:
        return 'material %s with adiabatic heating (thermal) has no compiled version' % type(mat).__name__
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


def why_not(block):
    r"""Reason why ``block`` has no compiled version, ``''`` if it has one

    Parameters
    ----------
    block : object
        Element block of a :class:`~crashproof.explicit.model.CrashModel`.

    Returns
    -------
    str
    """
    t = type(block)
    if t in (Hex8R, FusedHex8R):
        return _material_reason(block.material)
    if t in (TShell8, FusedTShell8):
        return _material_reason(block.material)
    if t in (Tet4, FusedTet4):
        if block.pressure != 'element':
            return "Tet4 with pressure = 'nodal' (average nodal pressure) has no compiled version"
        return _material_reason(block.material)
    if t in (Cohesive8, FusedCohesive8):
        m = block.material
        if type(m) is not BilinearTractionSeparation:
            return 'traction-separation law %s has no compiled version' % type(m).__name__
        if _unknown(m):
            return 'law with attributes unknown to the compiled path: %s' % ', '.join(sorted(_unknown(m)))
        return ''
    return 'block %s has no compiled solid version' % t.__name__


def supported(block):
    r"""``True`` if ``block`` is a :class:`Hex8R` or :class:`Cohesive8` (exactly) with a material
    the compiled block supports (see :func:`why_not`)"""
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


def _tab_buffer(mat, dev):
    r"""Curves of a tabulated hardening as one array (the values of
    ``TabulatedHardening._setup``), and the number of curves, rates and offsets of the settings
    vector (layout in ``csrc/fex_solid.h``, ``SolidMat``)"""
    h = getattr(mat, 'h', None)
    rates, off = [0.] * MAXRATE, [0] * (MAXRATE + 1)
    if type(h) is not TabulatedHardening:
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


def _material_params(m, extra):
    r"""Settings of the solid material ``m`` (entries 15.. of the Hex8R settings vector, layout
    in ``csrc/fex_solid_bind.h``); ``extra`` from :func:`_tab_buffer`"""
    nrate, rates, off = extra
    j2 = type(m) is not ElasticSolid
    lam = m.lam if not j2 else m.K - 2. * m.G / 3.
    p = [1 if j2 else 0, m.E, m.nu, m.rho, m.G, m.K, lam, m.wave_modulus]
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


class FusedHex8R(Hex8R):
    r""":class:`~crashproof.explicit.hex8r.Hex8R` with compiled ``forces`` (same parameters)"""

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
                     'E0', 'a0'):
            setattr(self, name, getattr(self, name).contiguous())
        tab, extra = _tab_buffer(self.material, dev)
        self.fe = torch.zeros(self.ne, 8, 3, dtype=torch.float64, device=dev)
        self.dte = torch.full((self.ne,), math.inf, dtype=torch.float64, device=dev)
        self._T = _csr(self.conn, dev) + [self.sig, self.sig_loc, self.sv, self.hgs, self.eint, self.ehg,
                                          self.evd, self.edis, self.V, self.active, self.V0, self.J0ci,
                                          self.E0, self.a0, tab, self.fe, self.dte]
        self._blk = _ext(dev).HexBlock(self._T, self._params(extra))

    def _stable_dt_compiled(self, solver):
        r"""Element time steps on the current geometry (``time_step = 'current'``), compiled
        (see :meth:`Hex8R._stable_dt_current <crashproof.explicit.hex8r.Hex8R._stable_dt_current>`:
        the same expression, one thread per element, no torch gradient evaluation)"""
        self._blk.dt(solver.X0.contiguous(), solver.u.contiguous(), solver.v.contiguous())
        return self.dte

    def _params(self, extra):
        r"""Settings vector of the compiled block (layout in ``csrc/fex_solid_bind.h``)"""
        p = [self.ne, int(getattr(self.material, 'nsv', 0)),
             {'viscous': 0, 'stiffness': 1, 'physical': 2, 'none': 3}[self.hourglass],
             0 if self.stress_update == 'corotational' else 1, 0 if self.gradient == 'fb' else 1,
             0 if self.bv_form == 'radioss' else 1, 0 if self.length == 'fb' else 1, 1 if self.icpre else 0,
             self.h, self.hq, self.hs, self.dn, self.b_lin, self.b_quad, self._c]
        p = p + _material_params(self.material, extra)
        p += [0 if self.hg_plastic == 'elastic' else 1, self.hg_min]
        return [float(x) for x in p]

    def _alpha(self, dt):
        h = getattr(self.material, 'h', None)
        return 1. if h is None else h.alpha(dt)

    def forces(self, s, dt):
        r"""Internal forces at the end of the increment, compiled (see
        :meth:`Hex8R.forces <crashproof.explicit.hex8r.Hex8R.forces>`): updates the block state in
        place and adds to ``s.fint``"""
        self._blk.forces(s.X0.contiguous(), s.u.contiguous(), s.v.contiguous(), s.fint, float(dt),
                         float(self._alpha(dt)))

    def forces_dev(self, s, dt):
        r""":meth:`forces` with the increment ``dt`` a device scalar (device-time mode of the
        solver; no synchronisation)"""
        h = getattr(self.material, 'h', None)
        al = torch.ones_like(dt) if h is None else _hardening_alpha(h, dt)
        dtv = torch.stack([dt, al])
        self._blk.forces_dev(s.X0.contiguous(), s.u.contiguous(), s.v.contiguous(), s.fint, dtv)


class FusedCohesive8(Cohesive8):
    r""":class:`~crashproof.explicit.cohesive.Cohesive8` with compiled ``forces`` and
    ``stable_dt_current`` (same parameters)"""

    def setup(self, solver):
        r"""Create the state tensors (torch block ``setup``) and the compiled block on the device
        of ``solver``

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
        block state in place and adds to ``s.fint``"""
        X0 = s.X0.contiguous()
        self._blk.forces(X0, s.u.contiguous(), s.fint, X0)

    def forces_dev(self, s, dt):
        r""":meth:`forces` in the device-time mode of the solver (the law does not use ``dt``)"""
        self.forces(s, dt)

    def stable_dt_current(self, solver):
        r"""Element time steps `\min_I 2\sqrt{m_I / S_I}` with the nodal masses of the model,
        compiled (see :meth:`Cohesive8.stable_dt_current
        <crashproof.explicit.cohesive.Cohesive8.stable_dt_current>`); updates ``S``"""
        self._blk.dt(solver.X0.contiguous(), solver.u.contiguous(), solver.mass.contiguous())
        return self.dte


class FusedTShell8(TShell8):
    r""":class:`~crashproof.explicit.tshell.TShell8` with compiled ``forces`` and
    ``stable_dt_current`` (same parameters)"""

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
        self._T = _csr(self.conn, dev) + [self.sig, self.sig_loc, self.sv, self.hgs, self.eint, self.ehg,
                                          self.evd, self.edis, self.V, self.active, self.failed_pts, self.V0,
                                          self.J0ci, self.E0, self.a0, tab, self.fe, self.dte]
        self._blk = _ext(dev).TshBlock(self._T, self._params(extra))

    def _params(self, extra):
        r"""Settings vector of the compiled block (layout in ``csrc/fex_solid_bind.h``)"""
        pad = lambda a: [float(x) for x in a] + [0.] * (MAXNT - self.N)
        p = [self.ne, self.N, int(getattr(self.material, 'nsv', 0)), 0 if self.gradient == 'fb' else 1,
             0 if self.length == 'fb' else 1, 0 if self.erosion == 'any' else 1, self.dn, self.b_lin,
             self.b_quad, self._c, self.nub, self.cap, math.sqrt(1. + self.b_lin ** 2) - self.b_lin]
        p += pad(self.zeta) + pad(self.w)
        p = p + _material_params(self.material, extra)
        p += [0 if self.hg_plastic == 'elastic' else 1, self.hg_min]
        return [float(x) for x in p]

    def forces(self, s, dt):
        r"""Internal forces at the end of the increment, compiled (see
        :meth:`TShell8.forces <crashproof.explicit.tshell.TShell8.forces>`): updates the block
        state in place and adds to ``s.fint``"""
        h = getattr(self.material, 'h', None)
        al = 1. if h is None else h.alpha(dt)
        self._blk.forces(s.X0.contiguous(), s.u.contiguous(), s.v.contiguous(), s.fint, float(dt), float(al))

    def forces_dev(self, s, dt):
        r""":meth:`forces` with the increment ``dt`` a device scalar (device-time mode)"""
        h = getattr(self.material, 'h', None)
        al = torch.ones_like(dt) if h is None else _hardening_alpha(h, dt)
        self._blk.forces_dev(s.X0.contiguous(), s.u.contiguous(), s.v.contiguous(), s.fint, torch.stack([dt, al]))

    def stable_dt_current(self, solver):
        r"""Element time steps on the current geometry, compiled (see
        :meth:`TShell8.stable_dt_current <crashproof.explicit.tshell.TShell8.stable_dt_current>`)"""
        self._blk.dt(solver.X0.contiguous(), solver.u.contiguous())
        return self.dte


class FusedTet4(Tet4):
    r""":class:`~crashproof.explicit.tetpenta.Tet4` (``pressure = 'element'``) with compiled
    ``forces`` and ``stable_dt_current`` (same parameters)"""

    def setup(self, solver):
        r"""Create the state tensors (torch block ``setup``) and the compiled block on the device
        of ``solver``

        Raises
        ------
        NotImplementedError
            For ``pressure = 'nodal'``, an unsupported material or a dtype other than
            ``torch.float64``.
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
        for name in ('sig', 'sig_loc', 'sv', '_dp', 'eint', 'evd', 'edis', 'V', 'active', 'failed_pts', 'V0',
                     'J0i', 'mfrac'):
            setattr(self, name, getattr(self, name).contiguous())
        f64 = dict(dtype=torch.float64, device=dev)
        self.fe = torch.zeros(ne, 4, 3, **f64)
        self.dte = torch.full((ne,), math.inf, **f64)
        tab, extra = _tab_buffer(self.material, dev)
        self._T = _csr(self.conn, dev) + [self.sig, self.sig_loc, self.sv, self._dp, self.eint, self.evd,
                                          self.edis, self.V, self.active, self.failed_pts, self.V0, self.J0i,
                                          self.mfrac, tab, self.fe, self.dte]
        self._blk = _ext(dev).TetBlock(self._T, self._params(extra))

    def _params(self, extra):
        r"""Settings vector of the compiled block (layout in ``csrc/fex_solid_bind.h``)"""
        p = [self.ne, int(getattr(self.material, 'nsv', 0)), 0 if self.stress_update == 'corotational' else 1,
             0 if self.bv_form == 'radioss' else 1, 0 if self.erosion == 'any' else 1, self.b_lin, self.b_quad,
             self._c, math.sqrt(1. + self.b_lin ** 2) - self.b_lin]
        return [float(x) for x in p + _material_params(self.material, extra)]

    def forces(self, s, dt):
        r"""Internal forces at the end of the increment, compiled (see
        :meth:`Tet4.forces <crashproof.explicit.tetpenta.Tet4.forces>`): updates the block
        state in place and adds to ``s.fint``"""
        h = getattr(self.material, 'h', None)
        al = 1. if h is None else h.alpha(dt)
        self._blk.forces(s.X0.contiguous(), s.u.contiguous(), s.v.contiguous(), s.fint, float(dt), float(al))

    def forces_dev(self, s, dt):
        r""":meth:`forces` with the increment ``dt`` a device scalar (device-time mode)"""
        h = getattr(self.material, 'h', None)
        al = torch.ones_like(dt) if h is None else _hardening_alpha(h, dt)
        self._blk.forces_dev(s.X0.contiguous(), s.u.contiguous(), s.v.contiguous(), s.fint, torch.stack([dt, al]))

    def stable_dt_current(self, solver):
        r"""Element time steps on the current geometry, compiled (see
        :meth:`Tet4.stable_dt_current <crashproof.explicit.tetpenta.Tet4.stable_dt_current>`)"""
        self._blk.dt(solver.X0.contiguous(), solver.u.contiguous())
        return self.dte


def fuse_solids(model, strict=False):
    r"""Switch the :class:`Hex8R`, :class:`TShell8`, :class:`Tet4` and :class:`Cohesive8` blocks
    of a model to their compiled versions, in place

    Parameters
    ----------
    model : CrashModel
        Model, before the solver is created.
    strict : bool, optional
        Raise for a :class:`Hex8R` / :class:`TShell8` / :class:`Tet4` / :class:`Cohesive8` block
        that has no compiled version.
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
        if t in (Hex8R, Cohesive8, TShell8, Tet4):
            r = why_not(b)
            if not r:
                b.__class__ = {Hex8R: FusedHex8R, Cohesive8: FusedCohesive8, TShell8: FusedTShell8,
                               Tet4: FusedTet4}[t]
                n += 1
                continue
            if strict:
                raise NotImplementedError('block %d (%s): %s' % (i, t.__name__, r))
            kept.append((i, t.__name__, r))
        else:
            kept.append((i, t.__name__, 'no compiled version of %s' % t.__name__))
    return n, kept
