r"""Time per increment of a sandwich plate with ElasticPlaneStress core, torch and compiled. Usage: python ply_speed.py"""
import time
import numpy as np
import torch
from crashproof.explicit.composite import LayeredSection, OrthotropicPlaneStress, Ply
from crashproof.explicit.fused_shell import fuse_model
from crashproof.explicit.model import CrashModel
from crashproof.explicit.plane_stress import ElasticPlaneStress
from crashproof.explicit.shell4 import ShellQEPH
from crashproof.explicit.solver import CrashSolver

n = 100
X = np.array([[4. * i, 4. * j, 0.] for j in range(n + 1) for i in range(n + 1)])
i = np.arange(len(X)).reshape(n + 1, n + 1)
c = np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4)
ud = OrthotropicPlaneStress(135e3, 9e3, 0.3, 5e3, 1.6e-9, G13=5e3, G23=3e3)
u = {}
for core, fuse in (('elastic', False), ('elastic', True), ('orthotropic', True)):
    foam = ElasticPlaneStress(70., 0.3, 8e-11) if core == 'elastic' else OrthotropicPlaneStress(70., 70., 0.3, 70. / 2.6, 8e-11)
    face = [Ply(0.25, a, ud) for a in (0., 90., 90., 0.)]
    m = CrashModel(X0=X, rot=np.ones(len(X), bool), blocks=[ShellQEPH(c, 14., LayeredSection(face + [Ply(12., 0., foam, 2)] + face), shear_factor='section')], T=1.)
    m.v0 = np.zeros_like(X)
    m.v0[:, 2] = 1e4 * np.sin(np.pi * X[:, 0] / 400.) * np.sin(np.pi * X[:, 1] / 400.)
    if fuse:
        assert fuse_model(m) == 1
    s = CrashSolver(m)
    for _ in range(20):
        s.step()
    t0 = time.perf_counter()
    for _ in range(100):
        s.step()
    print('%d shells, 10 points, %s core, %s: %.2f ms per increment (%d threads)' % (n * n, core, 'compiled' if fuse else 'torch', (time.perf_counter() - t0) * 10., torch.get_num_threads()), flush=True)
    u[core, fuse] = s.u.clone()
r = u['elastic', False]
for k, x in u.items():
    print(k, 'difference of the displacements to torch %.1e' % (float((x - r).abs().max() / r.abs().max())))
