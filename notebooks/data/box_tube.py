"""Axial crush of a square aluminium box tube: the model and the timing runs of the notebook
``tut_gpu_and_compiled``.

The tube (60 x 60 x 120 mm, 1.5 mm thick, ShellQEPH, Johnson-Cook plasticity) is fixed at the bottom; the
nodes of its top edge belong to a rigid body of 50 kg that moves down at 10 m/s; TYPE25
self-contact with friction 0.2. Units: mm, tonne, s, N, MPa.

As a script it runs the modes given on the command line and writes the timings (JSON) and the final displacements
(npz)::

    python box_tube.py OUT cuda 1000 20 torch compiled graph      # mesh of 20 elements per side
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))

SIDE, HEIGHT, THICK = 60., 120., 1.5


def build(n):
    """The model with ``n`` elements per side of the cross-section (8 n^2 shells)"""
    from crashproof.explicit.contact import Surface, Type25
    from crashproof.explicit.model import CrashModel, Prescribed
    from crashproof.explicit.plane_stress import J2JohnsonCookPlaneStress, JohnsonCookHardening
    from crashproof.explicit.rigid import RigidBody
    from crashproof.explicit.shell4 import ShellQEPH
    g = np.linspace(-SIDE / 2, SIDE / 2, n + 1)[:-1]
    h = SIDE / 2
    ring = np.vstack([np.c_[g, 0 * g - h], np.c_[0 * g + h, g], np.c_[-g, 0 * g + h], np.c_[0 * g - h, -g]])
    nc, nz = 4 * n, 2 * n
    z = np.linspace(0., HEIGHT, nz + 1)
    X = np.vstack([np.c_[ring, np.full(nc, zz)] for zz in z])
    # imperfection of 0.1 mm: one side pair out, the other in, half wave of 40 mm
    face = np.repeat([1., -1., 1., -1.], n)
    s = np.tile(np.cos(np.pi * g / SIDE), 4)
    nrm = np.repeat([[0., -1.], [1., 0.], [0., 1.], [-1., 0.]], n, axis=0)
    amp = 0.1 * np.sin(np.pi * z / 40.)
    X[:, :2] += (amp[:, None, None] * (face * s)[None, :, None] * nrm[None]).reshape(-1, 2)
    e = lambda k, i: k * nc + i % nc
    conn = np.array([[e(k, i), e(k, i + 1), e(k + 1, i + 1), e(k + 1, i)] for k in range(nz) for i in range(nc)])
    master = len(X)
    X = np.vstack([X, [[0., 0., HEIGHT]]])
    top = np.arange(nz * nc, (nz + 1) * nc)
    v0 = np.zeros_like(X)
    v0[np.r_[top, master], 2] = -1e4
    alu = J2JohnsonCookPlaneStress(70000., 0.33, 2.7e-9, JohnsonCookHardening(337., 343., 0.41))
    return CrashModel(
        X0=X, rot=np.ones(len(X), bool), blocks=[ShellQEPH(conn, THICK, alu)], v0=v0, T=1.,
        rigid=[RigidBody(master, top, mass=0.05, icog=3, name='top')],
        contacts=[Type25(Surface(conn, thick=THICK, kseg=70000. * THICK), fric=0.2)],
        prescribed=[Prescribed(np.arange(nc), range(6)), Prescribed(np.array([master]), (0, 1, 3, 4, 5))])


def solver(n, mode, device='cpu'):
    """Solver of the mode ``'torch'``, ``'compiled'`` or ``'graph'`` (compiled, CUDA graphs)"""
    from crashproof.explicit.fused_contact import fuse_contacts
    from crashproof.explicit.fused_rigid import fuse_rigid
    from crashproof.explicit.fused_shell import fuse_model
    from crashproof.explicit.solver import CrashSolver
    m = build(n)
    if mode != 'torch':
        fuse_model(m, strict=True); fuse_contacts(m, strict=True); fuse_rigid(m)
    return CrashSolver(m, device=device, cuda_graph=True if mode == 'graph' else None)


def timed_run(n, mode, device='cpu', steps=1000, warm=20):
    """Run ``steps`` increments; the first ``warm`` are left out of the time"""
    import torch
    sync = torch.cuda.synchronize if device == 'cuda' else (lambda: None)
    s = solver(n, mode, device)
    for _ in range(warm):
        s.step()
    sync(); t0 = time.perf_counter()
    for _ in range(steps - warm):
        s.step()
    sync()
    wall = time.perf_counter() - t0
    return dict(n=n, mode=mode, device=device, shells=len(s.model.blocks[0].conn), steps=steps, t=float(s.t),
                ms_per_inc=1e3 * wall / (steps - warm), IE=float(s.E['ALLIE']), KE=float(s.E['ALLKE'])), s.u.cpu().numpy()


if __name__ == '__main__':
    import torch
    out, device, steps, n = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    name = torch.cuda.get_device_name(0) if device == 'cuda' else 'cpu'
    res, U = [], {}
    for mode in sys.argv[5:]:
        k = min(steps, 200) if mode == 'torch' and n > 20 else steps
        r, u = timed_run(n, mode, device, k)
        r.update(device_name=name, torch=torch.__version__)
        res.append(r); U[mode] = u
        print(r, flush=True)
    with open(out + '.json', 'w') as f:
        json.dump(res, f, indent=1)
    if n <= 20:
        np.savez_compressed(out + '.npz', **U)
