r"""Fused explicit solver: the increment of :class:`fextorch.solver.Solver` as one compiled
routine (csrc/fex_core.h), on CPU (OpenMP) or CUDA (three kernels per increment).

The torch Solver builds the model data (mass, mass scaling, wave speeds, groups); this class
packs the state into flat tensors shared with the extension, advances many increments per
call, and syncs the per-group views (``g['sv']``, ``g['ener']``, ``g['Tj']``) and energies
on demand (:meth:`sync`) for output.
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
NS = 31


def _ext(device):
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
    def __init__(self, model, device='cpu', dtype=torch.float64, block_e=64, block_n=128):
        super().__init__(model, device=device, dtype=dtype)
        self.ext = _ext(self.dev)
        self.block_e, self.block_n = block_e, block_n
        dev, ne, nn = self.dev, self.ne, self.nn
        i32 = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.int32, device=dev)
        conn = model.conn
        flat = conn.ravel()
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
        # materials
        types, gn, lam, mu, sy = [], [], [], [], []
        C = np.zeros((4, 36))
        ccf = np.zeros((4, 23))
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
        self.ext.set_mats(types, gn, lam, mu, sy, torch.as_tensor(C), torch.as_tensor(ccf))
        self.del_any = 1 if model.del_mode == 'any' else 0
        self.detJ0c = self.detJ0.contiguous()
        self.jdel, self.del_inv = float(model.jdel), 1 if model.del_inverted else 0

    def _tensors(self):
        return [self.X0, self.u, self.du, self.v, self.a, self.rf, self.fint, self.mass, self.pval, self.presc8,
                self.wkn, self.node_ptr, self.node_adj, self.conn32, self.Qf, self.emat32, self.rho_s, self.cd,
                self.stress, self.le, self.sdv, self.Tjf, self.enerf, self.ipact8, self.eact8, self.fe, self.eie,
                self.evd, self.detJ0c]

    def advance(self, n, dt=None):
        dt = self.dt if dt is None else dt
        args = [self._tensors(), self.ne, self.nn, self.b1, self.b2, self.del_any, self.jdel, self.del_inv, self.t, self.dt_prev, dt,
                self.T_amp, int(n)]
        if self.dev.type == 'cuda':
            args += [self.block_e, self.block_n]
        self.t, self.dt_prev = self.ext.advance(*args)
        self.inc += int(n)
        self._synced = False

    def step(self, dt=None):
        dt = self.dt if dt is None else dt
        if self.t + dt > self.T * (1 - 1e-12):
            dt = self.T - self.t
        self.advance(1, dt)

    def advance_to(self, t_target):
        r"""Advance to t_target (or T) with the fixed dt; the last increment is shortened to hit T"""
        t_target = min(t_target, self.T)
        n = int(np.floor((t_target - self.t) / self.dt * (1 + 1e-12)))
        if n > 0:
            self.advance(n)
        if self.t < t_target * (1 - 1e-12) and t_target >= self.T * (1 - 1e-12):
            self.step(self.T - self.t)

    def sync(self):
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
        self.sync()
        return super().history()
