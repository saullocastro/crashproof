r"""
=====================================================================
Fused explicit solver (:mod:`fextorch.fused`)
=====================================================================

.. currentmodule:: fextorch.fused

The increment of :meth:`fextorch.solver.Solver.step` as one compiled routine,
``csrc/fex_core.h``, built as a torch C++ extension for the CPU (OpenMP) and
for CUDA (three kernels per increment). :class:`FusedSolver` uses the
constructor of :class:`fextorch.solver.Solver` for the model data (mass, mass
scaling, wave speeds, material groups, increment), packs the state into flat
tensors shared with the extension, and advances many increments per call.
Its results equal those of the torch solver to round-off.

The extension is compiled on first use with
``torch.utils.cpp_extension.load`` and cached. Environment variables:

``FEX_BUILD_DIR``
    Build directory, default ``~/.cache/fex_build``; the CPU and CUDA
    modules go to its subdirectories ``cpu`` and ``cuda``.
``CXX``
    Host compiler; if unset and ``x86_64-conda-linux-gnu-g++`` is on the
    ``PATH``, that compiler is used.
``TORCH_CUDA_ARCH_LIST``
    Set to ``8.0`` if unset, see :func:`_ext`.
``FEX_NOFMAD``
    If set, the CUDA module is compiled with ``-fmad=false`` (no fused
    multiply-add contraction), which brings the last bits closer to the CPU
    build.
"""
import os
import shutil

import numpy as np
import torch
from torch.utils.cpp_extension import load

from .solver import Solver
from .materials.basic import ElasticIso, J2PerfectPlastic, ElasticOrtho

CSRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'csrc')
_EXT = {}
MAXMAT = 8     # material slots of the extension (csrc/fex_core.h MAXMAT)
NS = 31       # state variables per point in the packed array (largest over the materials, ccf3d)


def _ext(device):
    r"""Compiled extension module for a device type, built on first use

    Parameters
    ----------
    device : torch.device
        Device; ``'cuda'`` selects the CUDA module, anything else the CPU one.

    Returns
    -------
    module
        Extension with the functions ``set_mats`` and ``advance``.

    Notes
    -----
    Both modules are compiled with ``-O3 -std=c++17 -DFEX_HAVE_CCF3D`` (the
    ccf3d material of ``csrc/ccf3d.cuh`` included), the CPU module with
    ``-fopenmp``. The CUDA module is compiled with ``-arch=sm_80 -lineinfo``,
    and ``TORCH_CUDA_ARCH_LIST`` defaults to ``8.0``: torch then derives the
    same build flags on a node without a GPU and on an A100 node, so a module
    built on a login node is reused on the GPU nodes instead of being
    rebuilt. Another GPU architecture needs these two settings changed.

    """
    kind = 'cuda' if device.type == 'cuda' else 'cpu'
    if kind in _EXT:
        return _EXT[kind]
    build = os.environ.get('FEX_BUILD_DIR', os.path.join(os.path.expanduser('~'), '.cache', 'fex_build'))
    build = os.path.join(build, kind)
    os.makedirs(build, exist_ok=True)
    if 'CXX' not in os.environ:
        gxx = shutil.which('x86_64-conda-linux-gnu-g++')
        if gxx:
            os.environ['CXX'] = gxx
    flags = ['-O3', '-DFEX_HAVE_CCF3D', '-std=c++17']
    if kind == 'cpu':
        mod = load(name='fex_cpu', sources=[os.path.join(CSRC, 'fex_cpu.cpp')], extra_cflags=flags + ['-fopenmp'],
                   extra_ldflags=['-fopenmp'], extra_include_paths=[CSRC], build_directory=build, verbose=False)
    else:
        # fixed arch list: the same build flags on a login node (no GPU) and on an A100 node, so a
        # prebuilt module is reused
        os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '8.0')
        cuflags = ['-O3', '-DFEX_HAVE_CCF3D', '-std=c++17', '-arch=sm_80', '-lineinfo']
        if os.environ.get('FEX_NOFMAD'):
            cuflags.append('-fmad=false')
        mod = load(name='fex_cuda', sources=[os.path.join(CSRC, 'fex_cuda.cu')], extra_cflags=flags,
                   extra_cuda_cflags=cuflags, extra_include_paths=[CSRC], build_directory=build, verbose=False)
    _EXT[kind] = mod
    return mod


class FusedSolver(Solver):
    r"""Explicit solver with the increment compiled for CPU (OpenMP) or CUDA

    Same model, state and output as :class:`fextorch.solver.Solver`; the
    increment runs in the extension, many increments per call of
    :meth:`advance`. The per-group views of the torch solver (``g['sv']``,
    ``g['ener']``, ``g['Tj']``), ``ipact``, ``eact`` and the energies ``E`` are
    refreshed only by :meth:`sync` (called by :meth:`history`); ``u``, ``v``,
    ``a``, ``fint``, ``rf``, ``stress`` and ``le`` are updated in place.

    Parameters
    ----------
    model : :class:`fextorch.solver.Model`
        The model. At most 8 materials (MAXMAT of csrc/fex_core.h), each one of
        :class:`fextorch.materials.basic.ElasticIso`,
        :class:`fextorch.materials.basic.J2PerfectPlastic`,
        :class:`fextorch.materials.basic.ElasticOrtho` or
        :class:`fextorch.materials.ccf3d_mat.CCF3D`, with at most 31 state
        variables per point.
    device : str or torch.device, optional
        ``'cpu'`` or ``'cuda'``. Default ``'cpu'``.
    dtype : torch.dtype, optional
        Must be ``torch.float64`` (the extension works in double precision).
        Default ``torch.float64``.
    block_e : int, optional
        CUDA threads per block of the element kernel. Default 64.
    block_n : int, optional
        CUDA threads per block of the two node kernels. Default 128.

    Raises
    ------
    NotImplementedError
        If a material is of another type.

    See Also
    --------
    fextorch.solver.Solver : the torch reference, with the theory in the
        Notes of :meth:`fextorch.solver.Solver.step`.

    Notes
    -----
    **Packing.** The element forces are written per element into ``fe``
    (ne, 24) and gathered per node in a fixed order, so the sum does not
    depend on thread scheduling and no atomic operations are needed: the
    entries of node `n` are ``fe.view(-1)[node_adj[k] + i]`` for ``k`` in
    ``node_ptr[n]:node_ptr[n + 1]``, with ``node_adj = 24 e + 3 a`` for each
    occurrence of `n` as local node `a` of element `e`, in increasing order of
    the flattened connectivity. The state variables of all materials are in
    one array ``sdv`` (ne, 8, 31), the Jaumann frames in ``Tjf`` (ne, 8, 9),
    the dissipated energies in ``enerf`` (ne, 8), the deletion flags in
    ``ipact8`` and ``eact8`` (uint8). The energies are accumulated per element
    (``eie`` for ALLIE, ``evd`` for ALLVD) and per node (``wkn`` for ALLWK) and
    summed by :meth:`sync`. The material constants are copied once by
    ``set_mats`` into a table of the extension (constant memory on CUDA); the
    table is global to the module, so only one model's materials are active
    at a time in a process.

    **Increment.** Per increment the host evaluates the smooth-step
    amplitude, and the extension runs three phases: node predictor
    (half-step velocity, displacement), element (strain increment, frame,
    material, deletion, bulk viscosity, element forces and energies; one
    thread per element) and node force (gather, accelerations, reactions,
    external work). On CUDA the three kernels are launched on the current
    stream, whose order separates the phases; there is no synchronisation
    between increments.

    **Deletion.** As in the torch solver, a point is deleted only if its
    material has a deletion state variable (``delete_sdv``, from ``*Depvar,
    delete=`` of the deck), when that variable is not positive; a ccf3d
    material without ``delete=`` never deletes points, whatever its state
    variable 31 (Abaqus behaves so; the kernel used to delete ccf3d points on
    state variable 31 in all cases).

    """
    def __init__(self, model, device='cpu', dtype=torch.float64, block_e=64, block_n=128):
        super().__init__(model, device=device, dtype=dtype)
        self.ext = _ext(self.dev)
        self.block_e, self.block_n = block_e, block_n
        dev, ne, nn = self.dev, self.ne, self.nn
        i32 = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.int32, device=dev)
        conn = model.conn
        flat = conn.ravel()
        # node -> element-force entries (CSR): fixed gather order for the internal forces
        order = np.argsort(flat, kind='stable')
        cnt = np.bincount(flat, minlength=nn)
        self.node_ptr = i32(np.concatenate([[0], np.cumsum(cnt)]))
        self.node_adj = i32(24 * (order // 8) + 3 * (order % 8))
        self.conn32 = i32(conn)
        self.emat32 = i32(model.emat)
        self.Qf = self.Q.reshape(ne, 9).contiguous()
        self.presc8 = self.presc.to(torch.uint8).contiguous()
        z = lambda *s: torch.zeros(*s, dtype=dtype, device=dev)
        self.sdv = z(ne, 8, NS)
        self.Tjf = z(ne, 8, 9)
        self.enerf = z(ne, 8)
        for g in self.groups:
            k = g['sv'].shape[-1]
            self.sdv[g['idx'], :, :k] = g['sv']
            if 'Tj' in g:
                self.Tjf[g['idx']] = g['Tj'].reshape(-1, 8, 9)
        self.ipact8 = self.ipact.to(torch.uint8).contiguous()
        self.eact8 = self.eact.to(torch.uint8).contiguous()
        self.fe = z(ne, 24)
        self.eie, self.evd, self.wkn = z(ne), z(ne), z(nn)
        self.rf = z(nn, 3)
        self.v, self.a, self.u, self.fint = self.v.contiguous(), self.a.contiguous(), self.u.contiguous(), self.fint.contiguous()
        self.du = z(nn, 3)
        # material table: type codes 0 iso elastic, 1 J2, 2 orthotropic, 3 ccf3d; at most MAXMAT materials
        types, gn, lam, mu, sy = [], [], [], [], []
        C = np.zeros((MAXMAT, 36))
        ccf = np.zeros((MAXMAT, 23))
        for k, mt in enumerate(model.materials):
            nm = type(mt).__name__
            gn.append(1 if mt.frame == 'gn' else 0)
            if isinstance(mt, J2PerfectPlastic):
                types.append(1); lam.append(mt.lam); mu.append(mt.mu); sy.append(mt.sy)
            elif isinstance(mt, ElasticIso):
                types.append(0); lam.append(mt.lam); mu.append(mt.mu); sy.append(0.)
            elif isinstance(mt, ElasticOrtho):
                types.append(2); lam.append(0.); mu.append(0.); sy.append(0.); C[k] = mt.C_np.ravel()
            elif nm == 'CCF3D':
                types.append(3); lam.append(0.); mu.append(0.); sy.append(0.); ccf[k] = mt.props[:23]
            else:
                raise NotImplementedError(nm)
        # point deletion variable of each material: only where the deck names one (*Depvar,
        # delete=), as the torch Solver and Abaqus; -1 for none
        dels = [-1 if getattr(mt, 'delete_sdv', None) is None else int(mt.delete_sdv) for mt in model.materials]
        if any(d >= NS for d in dels):
            raise NotImplementedError('deletion state variable beyond %d' % NS)
        self.ext.set_mats(types, gn, lam, mu, sy, torch.as_tensor(C), torch.as_tensor(ccf), dels)
        self.del_any = 1 if model.del_mode == 'any' else 0
        self.detJ0c = self.detJ0.contiguous()
        self.jdel, self.del_inv = float(model.jdel), 1 if model.del_inverted else 0

    def _tensors(self):
        r"""State and model tensors in the order expected by the extension

        Returns
        -------
        list of tensor
            The 29 tensors of ``make_arrays`` in ``csrc/fex_bind_common.h``.

        """
        return [self.X0, self.u, self.du, self.v, self.a, self.rf, self.fint, self.mass, self.pval, self.presc8,
                self.wkn, self.node_ptr, self.node_adj, self.conn32, self.Qf, self.emat32, self.rho_s, self.cd,
                self.stress, self.le, self.sdv, self.Tjf, self.enerf, self.ipact8, self.eact8, self.fe, self.eie,
                self.evd, self.detJ0c]

    def advance(self, n, dt=None):
        r"""Advance ``n`` increments of the same size in one call

        The increments are not shortened at the step time ``T``; use
        :meth:`advance_to` or :meth:`step` to end at ``T``. On CUDA the call
        returns once the kernels are queued.

        Parameters
        ----------
        n : int
            Number of increments.
        dt : float, optional
            Increment, in s. Default ``None``, :attr:`dt`.

        """
        dt = self.dt if dt is None else dt
        args = [self._tensors(), self.ne, self.nn, self.b1, self.b2, self.del_any, self.jdel, self.del_inv, self.t, self.dt_prev, dt,
                self.T_amp, int(n)]
        if self.dev.type == 'cuda':
            args += [self.block_e, self.block_n]
        self.t, self.dt_prev = self.ext.advance(*args)
        self.inc += int(n)
        self._synced = False

    def step(self, dt=None):
        r"""Advance one increment, shortened to end at the step time ``T`` if needed

        Parameters
        ----------
        dt : float, optional
            Increment, in s. Default ``None``, :attr:`dt`.

        """
        dt = self.dt if dt is None else dt
        if self.t + dt > self.T * (1 - 1e-12):
            dt = self.T - self.t
        self.advance(1, dt)

    def advance_to(self, t_target):
        r"""Advance with the increment :attr:`dt` up to a target time

        Runs the whole increments that fit before ``t_target`` in one call.
        If the target is the step time ``T``, a last, shorter increment ends
        exactly at ``T``; otherwise the time reached may be up to one
        increment short of ``t_target``.

        Parameters
        ----------
        t_target : float
            Target time, in s; values beyond ``T`` are taken as ``T``.

        """
        t_target = min(t_target, self.T)
        n = int(np.floor((t_target - self.t) / self.dt * (1 + 1e-12)))
        if n > 0:
            self.advance(n)
        if self.t < t_target * (1 - 1e-12) and t_target >= self.T * (1 - 1e-12):
            self.step(self.T - self.t)

    def sync(self):
        r"""Refresh the per-group views, deletion flags and energies from the packed state

        Sets ``g['sv']``, ``g['ener']`` and ``g['Tj']`` of each group, ``ipact``,
        ``eact`` and the energies ``ALLIE``, ``ALLVD``, ``ALLWK`` (sums of the
        per-element and per-node accumulators) and ``ALLKE``. Does nothing if
        no increment was run since the last call. The views are copies: they
        are not written back to the extension.

        """
        if getattr(self, '_synced', False):
            return
        for g in self.groups:
            k = g['sv'].shape[-1]
            g['sv'] = self.sdv[g['idx'], :, :k]
            g['ener'] = self.enerf[g['idx']]
            if 'Tj' in g:
                g['Tj'] = self.Tjf[g['idx']].reshape(-1, 8, 3, 3)
        self.ipact = self.ipact8.bool()
        self.eact = self.eact8.bool()
        E = self.E
        E['ALLIE'] = self.eie.sum()
        E['ALLVD'] = self.evd.sum()
        E['ALLWK'] = self.wkn.sum()
        E['ALLKE'] = 0.5 * (self.mass[:, None] * self.v * self.v).sum()
        self._synced = True

    def history(self):
        r"""Output of the current increment, after :meth:`sync`

        Returns
        -------
        out : dict
            As :meth:`fextorch.solver.Solver.history`.

        """
        self.sync()
        return super().history()
