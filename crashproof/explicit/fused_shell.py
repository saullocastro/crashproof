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
``return_map`` ``'converged'`` and ``'radioss'``, all strain-rate options), 1 to 10 points
through the thickness, thickness update, erosion, all options of the two blocks. Not
supported: layered sections (:class:`~crashproof.explicit.composite.LayeredSection`) and other
materials (:func:`fuse_model` leaves such blocks in torch). The attributes ``_sv_old`` of the
torch blocks and ``material.last_yield`` are not maintained.

The extension is compiled on first use with ``torch.utils.cpp_extension.load`` and cached in
``$FEX_BUILD_DIR/shell_cpu`` or ``shell_cuda`` (default ``~/.cache/crashproof_build``);
``TORCH_CUDA_ARCH_LIST`` defaults to ``8.0`` and ``FEX_NOFMAD`` adds ``-fmad=false``, as in
:mod:`crashproof.fused`.
"""
import math
import os
import shutil
import weakref

import numpy as np
import torch
from torch.utils.cpp_extension import load

from .plane_stress import ElasticPlaneStress, J2JohnsonCookPlaneStress
from .shell4 import Shell4, ShellQEPH

__all__ = ['FusedShell4', 'FusedShellQEPH', 'fuse_model', 'supported']

CSRC = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'csrc')
MAXN = 10
_EXT = {}


def _ext(device):
    r"""Compiled extension module (``ShellBlock`` class) for a device type, built on first use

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
    build = os.path.join(build, 'shell_' + kind)
    os.makedirs(build, exist_ok=True)
    if 'CXX' not in os.environ:
        gxx = shutil.which('x86_64-conda-linux-gnu-g++')
        if gxx:
            os.environ['CXX'] = gxx
    flags = ['-O3', '-std=c++17']
    if kind == 'cpu':
        mod = load(name='fex_shell_cpu', sources=[os.path.join(CSRC, 'fex_shell_cpu.cpp')],
                   extra_cflags=flags + ['-fopenmp'], extra_ldflags=['-fopenmp'], extra_include_paths=[CSRC],
                   build_directory=build, verbose=False)
    else:
        os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '8.0')
        cuflags = ['-O3', '-std=c++17', '-arch=sm_80', '-lineinfo']
        if os.environ.get('FEX_NOFMAD'):
            cuflags.append('-fmad=false')
        mod = load(name='fex_shell_cuda', sources=[os.path.join(CSRC, 'fex_shell_cuda.cu')],
                   extra_cflags=flags, extra_cuda_cflags=cuflags, extra_include_paths=[CSRC],
                   build_directory=build, verbose=False)
    _EXT[kind] = mod
    return mod


def supported(block):
    r"""``True`` if ``block`` is a :class:`Shell4` or :class:`ShellQEPH` (exactly, not a subclass)
    with a material the compiled block supports"""
    if type(block) not in (Shell4, ShellQEPH, FusedShell4, FusedShellQEPH):
        return False
    mat = block.material
    if type(mat) not in (ElasticPlaneStress, J2JohnsonCookPlaneStress):
        return False
    return not hasattr(mat, 'zeta') and int(getattr(mat, 'nsv', 0)) <= 3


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
                     'edrill'):
            setattr(self, name, getattr(self, name).contiguous())
        if self._qeph:
            self.hgd = self.hgd.contiguous()
        hgd = self.hgd if self._qeph else torch.zeros(ne, 7, **f64)
        self._T = [i32(self.conn), i32(nodes), i32(nptr), i32(order), self.thk, self.sig, self.sv, self.off,
                   self.active, self.tau, self.Nres, self.Mres, self.Qres, hg.contiguous(), self.eint, self.ehg,
                   self.edis, self._estab, self.fe, self.dte, self.mdr, self.edrill, hgd]
        self._blk = _ext(dev).ShellBlock(self._T, self._params())
        self._u_ref, self._u_ver = None, -1

    def _params(self):
        r"""Settings vector of the compiled block (layout in ``csrc/fex_shell_bind.h``)"""
        m = self.material
        j2 = isinstance(m, J2JohnsonCookPlaneStress)
        h = m.h if j2 else None
        rot = {'none': 0, 'full': 1, 'normal': 2, 'radioss': 3}[self.rotation_correction]
        p = [1 if self._qeph else 0, self.ne, self.N, int(getattr(m, 'nsv', 0)), self.ishell,
             0 if self.frame == 'bisector' else 1, rot, 0 if self.hg_energy == 'trapezoid' else 1,
             1 if self.ithick else 0, 1 if getattr(self, 'projection', False) else 0,
             self.hm, self.hf, self.hr, self.kshear, getattr(self, 'dn', 0.), getattr(self, 'dm', 0.),
             self.wave_speed, getattr(self, 'dt_damping', 0.),
             1 if j2 else 0, m.E, m.nu, m.rho, m.G, m.A11]
        if j2:
            p += [h.a, h.b, h.n, h.eps_max, h.sig_max, h.c, h.eps_dot0, h.icc, h.vp, m.iplas,
                  1 if m.return_map == 'radioss' else 0, m.maxit, m.tol]
        else:
            p += [0.] * 13
        pad = lambda t: list(t.cpu().numpy()) + [0.] * (MAXN - self.N)
        p += pad(self.zeta) + pad(self.wN) + pad(self.wM)
        p += [self.drilling]
        zhu = bool(getattr(self, 'zhu', False))
        p += [(2 if self.drill_coupling == 'radioss' else 1) if zhu else 0, getattr(self, 'kdrill', 0.) if zhu else 0.]
        return [float(x) for x in p]

    def forces(self, s, dt):
        r"""Internal forces and moments at the end of the increment, compiled (see the torch
        ``forces`` of the block): updates the block state in place and adds to ``s.fint``,
        ``s.mint``"""
        m = self.material
        alpha = m.h.alpha(dt) if isinstance(m, J2JohnsonCookPlaneStress) else 1.
        u = s.u.contiguous()
        self._blk.forces(s.X0.contiguous(), u, s.v.contiguous(), s.w.contiguous(), s.fint, s.mint,
                         float(dt), float(alpha))
        self._u_ref, self._u_ver = weakref.ref(s.u), s.u._version

    def _alpha_t(self, dt):
        r"""Strain-rate filter coefficient of the material for a device increment ``dt`` (as
        ``material.h.alpha``, on the device)"""
        m = self.material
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


class FusedShell4(_FusedShellMixin, Shell4):
    r""":class:`~crashproof.explicit.shell4.Shell4` with compiled ``forces`` (same parameters)"""


class FusedShellQEPH(_FusedShellMixin, ShellQEPH):
    r""":class:`~crashproof.explicit.shell4.ShellQEPH` with compiled ``forces`` (same parameters)"""


def fuse_model(model, strict=False):
    r"""Switch the shell blocks of a model to their compiled versions, in place

    Parameters
    ----------
    model : CrashModel
        Model, before the solver is created.
    strict : bool, optional
        Raise for a :class:`Shell4` / :class:`ShellQEPH` block with an unsupported material.
        Default ``False``: such blocks stay in torch.

    Returns
    -------
    int
        Number of blocks switched.
    """
    n = 0
    for b in model.blocks:
        if type(b) in (Shell4, ShellQEPH):
            if supported(b):
                b.__class__ = FusedShellQEPH if type(b) is ShellQEPH else FusedShell4
                n += 1
            elif strict:
                raise NotImplementedError('block with material %s' % type(b.material).__name__)
    return n
