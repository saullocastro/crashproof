r"""Domain decomposition (:mod:`crashproof.explicit.distributed`) against one process.

Each case runs in one process (:class:`~crashproof.explicit.solver.CrashSolver`) and with ``--nprocs``
processes (:class:`~crashproof.explicit.distributed.DistributedSolver`), both with ``--threads`` threads;
compared are the nodal fields every 50 increments, all element states at the end, the time increments and the
energies. Printed: number of arrays that differ in any bit and the largest relative difference.

    ~/bin/pyfex verif/crash/distributed/check_distributed.py [--nprocs 2 4] [--device cpu|cuda]
        [--backend gloo|nccl] [--threads 1] [case ...]

Cases (``CASES``): ``<model>/<torch|fused|dev>``, ``dev`` the compiled blocks in the device-time mode.

* ``mixed``: a hexahedral base (J2, clamped), a Shell4 wall and a ShellQEPH flange sharing its nodes, irregular
  mesh, initial velocities, added masses, a load, a prescribed velocity and displacement, plastic flow and
  element deletion;
* ``fixed``: the same with clamped supports only (the device-time mode has no loads);
* ``scaled``: ``mixed`` with conventional mass scaling;
* ``ply``: a layered PlyDamage plate (Shell4) with damage, and time-step deletion with a ratio;
* ``shells``: Shell3, Shell4FI and Shell4 sheets that share edges;
* ``solids``: TShell8, Penta6 and Tet4 boxes (not connected to each other);
* ``hooks``: ``mixed`` with clamped supports, two rigid bodies and three rigid walls (fixed and moving planes with
  friction, a sphere);
* ``tet10``: a Tet10M box.
"""
import argparse
import os
import sys
import tempfile
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
from crashproof.explicit.composite import LayeredSection, Ply  # noqa: E402
from crashproof.explicit.hex8r import ElasticSolid, Hex8R  # noqa: E402
from crashproof.explicit.model import Amplitude, CrashModel, Load, Prescribed  # noqa: E402
from crashproof.explicit.plane_stress import J2JohnsonCookPlaneStress, JohnsonCookHardening  # noqa: E402
from crashproof.explicit.ply_damage import HashinCriterion, PlyDamage  # noqa: E402
from crashproof.explicit.rigid import RigidBody, RigidPredictor  # noqa: E402
from crashproof.explicit.rwall import RigidWallPlane  # noqa: E402
from crashproof.explicit.rwall_shapes import RigidWallSphere  # noqa: E402
from crashproof.explicit.shell3 import Shell3  # noqa: E402
from crashproof.explicit.shell4 import Shell4, ShellQEPH, set_dt_delete  # noqa: E402
from crashproof.explicit.shell4fi import Shell4FI  # noqa: E402
from crashproof.explicit.solid_materials import J2JohnsonCookSolid  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402
from crashproof.explicit.tetpenta import Penta6, Tet4, Tet10M, box_mesh  # noqa: E402
from crashproof.explicit.tshell import TShell8  # noqa: E402

E, NU, RHO = 210000., 0.3, 7.85e-9
NODAL = ('u', 'v', 'a', 'w', 'wdot', 'th', 'rf', 'rm', 'fint', 'mint')
ELEM = ('sig', 'sig_loc', 'sv', 'thk', 'eint', 'ehg', 'edis', 'edmd', 'active', 'off', 'hgs', 'hgf', 'tau', 'V')
EVERY = 50


def _grid(nx, ny):
    g = lambda i, j: j * (nx + 1) + i
    return np.array([[g(i, j), g(i + 1, j), g(i + 1, j + 1), g(i, j + 1)] for j in range(ny) for i in range(nx)])


def mixed(loads=True, dt_target=0.):
    rng = np.random.default_rng(5)
    nx, ny, nz, h = 10, 6, 3, 5.
    g = lambda i, j, k: k * (nx + 1) * (ny + 1) + j * (nx + 1) + i
    X = [[h * i, h * j, h * k] for k in range(nz + 1) for j in range(ny + 1) for i in range(nx + 1)]
    hexa = np.array([[g(i, j, k), g(i + 1, j, k), g(i + 1, j + 1, k), g(i, j + 1, k),
                      g(i, j, k + 1), g(i + 1, j, k + 1), g(i + 1, j + 1, k + 1), g(i, j + 1, k + 1)]
                     for k in range(nz) for j in range(ny) for i in range(nx)])
    # wall on the middle line of the top face, its first row of nodes those of the base
    nw, n0 = 8, len(X)
    w = lambda i, k: g(i, ny // 2, nz) if k == 0 else n0 + (k - 1) * (nx + 1) + i
    X += [[h * i, h * (ny // 2), h * (nz + k)] for k in range(1, nw + 1) for i in range(nx + 1)]
    wall = np.array([[w(i, k), w(i + 1, k), w(i + 1, k + 1), w(i, k + 1)] for k in range(nw) for i in range(nx)])
    # flange on the top edge of the wall
    nf, n1 = 4, len(X)
    f = lambda i, j: w(i, nw) if j == 0 else n1 + (j - 1) * (nx + 1) + i
    X += [[h * i, h * (ny // 2 + j), h * (nz + nw)] for j in range(1, nf + 1) for i in range(nx + 1)]
    flange = np.array([[f(i, j), f(i + 1, j), f(i + 1, j + 1), f(i, j + 1)] for j in range(nf) for i in range(nx)])
    X = np.array(X, float)
    nn = len(X)
    X += 0.08 * h * rng.uniform(-1, 1, X.shape)
    rot = np.zeros(nn, bool)
    rot[np.unique(np.concatenate((wall, flange)))] = True
    jc = lambda e: JohnsonCookHardening(250., 400., 0.4, eps_max=e)
    shell = J2JohnsonCookPlaneStress(E, NU, RHO, jc(0.12))
    blocks = [Hex8R(hexa, J2JohnsonCookSolid(E, NU, RHO, JohnsonCookHardening(40., 400., 0.4)), hourglass='physical'),
              Shell4(wall, 1. + 0.2 * rng.uniform(size=len(wall)), shell, N=3), ShellQEPH(flange, 1.5, shell, N=5)]
    v0, w0 = np.zeros((nn, 3)), np.zeros((nn, 3))
    v0[n0:, 2] = -6e4
    v0[n0:] += 2e3 * rng.uniform(-1, 1, (nn - n0, 3))
    w0[rot] = 50. * rng.uniform(-1, 1, (int(rot.sum()), 3))
    T = 1e-3
    pr, lo, am = [Prescribed(np.arange((nx + 1) * (ny + 1)), (0, 1, 2))], [], None
    if loads:
        tip = np.array([f(i, nf) for i in range(nx + 1)])
        edge = np.array([w(0, k) for k in range(1, nw)])
        pr += [Prescribed(tip, (2, 3), 'velocity', np.stack((np.full(nx + 1, -6e4), rng.uniform(size=nx + 1)), 1)),
               Prescribed(edge, (0,), 'displacement', 2., Amplitude('smooth', T=T))]
        lo = [Load(np.array([w(i, 4) for i in range(nx + 1)]), 1, 50. * rng.uniform(size=nx + 1),
                   Amplitude('table', [0., T], [0., 1.])), Load(tip, 4, 20.)]
        am = np.zeros(nn)
        am[tip] = 1e-6
    return CrashModel(X0=X, rot=rot, blocks=blocks, prescribed=pr, loads=lo, added_mass=am, v0=v0, w0=w0, T=T,
                      dt_min_target=dt_target)


def hooks():
    r"""The mixed model with a rigid body on the free edge of the flange (master without elements, centre of mass),
    one with a moving master on the side of the wall, a rough plane under the flange, a heavy moving plane and a sphere"""
    m = mixed(False)
    X, n = m.X0, len(m.X0)
    tip, top = np.arange(n - 11, n), X[:, 2].max()
    side = np.array([4 * 77 + (k - 1) * 11 for k in range(3, 7)])          # wall nodes at x = 0
    flange = np.arange(n - 4 * 11, n - 11)
    m.X0 = np.vstack((X, X[tip].mean(0) + [0., 4., 1.], X[side].mean(0) + [-6., 0., 0.], [25., X[:, 1].max() + 4.5, top]))
    for k in ('v0', 'w0'):
        setattr(m, k, np.vstack((getattr(m, k), np.zeros((3, 3)))))
    m.v0[n] = [0., 0., -6e4]
    m.w0[n] = [300., 0., 20.]
    m.rot = np.r_[m.rot, False, True, False]
    m.prescribed.append(Prescribed([n + 1], (0, 3, 5), 'velocity', np.array([[-2e4, 200., 0.]])))
    m.loads.append(Load(np.array([n]), 0, 80.))
    m.rigid = [RigidBody(n, tip, mass=2e-6, J=(1e-4, 2e-4, 3e-4, 0., 0., 0.)),
               RigidBody(n + 1, side, mass=1e-6, J=(1e-5,) * 3 + (0.,) * 3, icog=3)]
    z = top - 5.
    m.walls = [RigidPredictor(m.rigid),
               RigidWallPlane((25., 0., z + 1.), (25., 0., z), nodes=np.append(flange, n), d_search=3., exclude=tip,
                              slide=2, fric=0.2),
               RigidWallPlane(m.X0[n + 2] - [0., 1., 0.], nodes=np.append(flange, n), node=n + 2, slide=2, fric=0.3,
                              mass=2e-4, v0=(0., -4e4, 0.)),
               RigidWallSphere(22., (25., 20., top - 14.), nodes=flange)]
    return m


def ply():
    rng = np.random.default_rng(6)
    n, h = 16, 5.
    X = np.array([[h * i, h * j, 0.] for j in range(n + 1) for i in range(n + 1)])
    X[:, :2] += 0.05 * h * rng.uniform(-1, 1, (len(X), 2))
    X[:, 2] += 0.02 * h * rng.uniform(-1, 1, len(X))
    m = PlyDamage(135000., 9000., 0.3, 5000., 1.6e-9, HashinCriterion(2200., 1200., 60., 150., 80.),
                  (12., 10., 0.6, 1.2), failure='fibre+matrix')
    sec = LayeredSection([Ply(0.25, a, m) for a in (0., 45., -45., 90.)])
    r = np.hypot(X[:, 0] - h * n / 2, X[:, 1] - h * n / 2)
    v0 = np.zeros_like(X)
    v0[r < 12., 2] = -1.2e5
    edge = np.nonzero((X[:, 0] < 0.4 * h) | (X[:, 0] > h * (n - 0.4)))[0]
    M = CrashModel(X0=X, rot=np.ones(len(X), bool), blocks=[Shell4(_grid(n, n), 1., sec)], v0=v0, T=1e-3,
                   prescribed=[Prescribed(edge, (0, 1, 2, 3, 4, 5))])
    set_dt_delete(M, ratio=0.999)
    return M


def shells():
    rng = np.random.default_rng(7)
    nx, ny, h = 12, 9, 4.
    X = np.array([[h * i, h * j, 0.] for j in range(ny + 1) for i in range(nx + 1)])
    X += 0.06 * h * rng.uniform(-1, 1, X.shape)
    c = _grid(nx, ny)
    a, b, d = np.split(c, 3)
    tri = np.concatenate((a[:, [0, 1, 2]], a[:, [0, 2, 3]]))
    m = J2JohnsonCookPlaneStress(E, NU, RHO, JohnsonCookHardening(250., 400., 0.4))
    v0 = np.zeros_like(X)
    v0[:, 2] = 4e4 * np.sin(np.pi * X[:, 0] / (h * nx)) * np.sin(np.pi * X[:, 1] / (h * ny))
    edge = np.nonzero(X[:, 1] < 0.4 * h)[0]
    return CrashModel(X0=X, rot=np.ones(len(X), bool), v0=v0, T=1e-3, prescribed=[Prescribed(edge, (0, 1, 2, 3))],
                      blocks=[Shell3(tri, 1., m, N=3), Shell4FI(b, 1., m, N=3), Shell4(d, 1.2, m, N=3)])


def solids(kinds=('hex', 'penta6', 'tet4')):
    X, blocks, off, v0 = [], [], 0, []
    J = J2JohnsonCookSolid(E, NU, RHO, JohnsonCookHardening(250., 400., 0.4))
    rng = np.random.default_rng(8)
    g = lambda i, j, k: k * 28 + j * 7 + i
    hx = np.array([[g(i, j, k), g(i + 1, j, k), g(i + 1, j + 1, k), g(i, j + 1, k), g(i, j, k + 1), g(i + 1, j, k + 1),
                    g(i + 1, j + 1, k + 1), g(i, j + 1, k + 1)] for k in range(2) for j in range(3) for i in range(6)])
    Xh = np.array([[2. * i, 2. * j, 1. * k] for k in range(3) for j in range(4) for i in range(7)])
    make = {'hex': TShell8, 'penta6': Penta6, 'tet4': Tet4, 'tet10': Tet10M}
    for q, kd in enumerate(kinds):
        x, c = (Xh, hx) if kd == 'hex' else box_mesh(6, 3, 2, (12., 6., 4.), kd)
        X.append(x + (0.03 * rng.uniform(-1, 1, x.shape) if kd != 'tet10' else 0.) + np.array([0., 10. * q, 0.]))
        v = np.zeros_like(x)
        v[:, 2] = -3e4 * (x[:, 0] / 12.) ** 2
        v0.append(v)
        blocks.append(make[kd](np.asarray(c) + off, J, **({'N': 3} if kd == 'hex' else {})))
        off += len(x)
    X = np.vstack(X)
    return CrashModel(X0=X, blocks=blocks, v0=np.vstack(v0), T=1e-3,
                      prescribed=[Prescribed(np.nonzero(X[:, 0] < 0.2)[0], (0, 1, 2))])


MODELS = {'hooks': (hooks, 400), 'mixed': (mixed, 400), 'fixed': (lambda: mixed(False), 400), 'scaled': (lambda: mixed(True, 1.2e-6), 200),
          'ply': (ply, 300), 'shells': (shells, 300), 'solids': (solids, 200),
          'tet10': (lambda: solids(('tet10',)), 200)}
CASES = ['hooks/torch', 'hooks/fused', 'mixed/torch', 'mixed/fused', 'fixed/dev', 'scaled/fused', 'ply/torch', 'ply/fused', 'ply/dev',
         'shells/torch', 'solids/torch', 'solids/fused', 'solids/dev', 'tet10/fused']


def _fuse(m):
    from crashproof.explicit.fused_shell import fuse_model
    fuse_model(m)
    return m


def _run(s, n, nodal, elements, energies):
    r"""Step ``s`` and collect ``{key: array}`` (``None`` in the processes other than 0)"""
    out, H = {}, []
    for k in range(1, n + 1):
        s.step()
        H.append([float(s.t), float(s.dt)])
        if k % EVERY == 0 or k == n:
            x = nodal(s)
            out.update({'n:%s@%d' % (q, k): v for q, v in (x or {}).items()})
            E1 = energies(s)
            out['E@%d' % k] = np.array([E1[q] for q in sorted(E1)])
    for i, d in enumerate(elements(s) or []):
        out.update({'e:%d:%s' % (i, q): v for q, v in d.items()})
    out['H'] = np.array(H)
    sh = getattr(s, 'shared', None) or s.model                 # state of the rigid bodies and walls
    num = lambda x: np.asarray(x.detach().cpu() if isinstance(x, torch.Tensor) else x, float)
    for i, r in enumerate(sh.rigid):
        out.update({'r:%d:%s' % (i, k): num(getattr(r, k)) for k in ('R', 'pi', 'F', 'Mc', 'rf', 'rm', 'V', 'w', 'ke')})
    for i, w in enumerate(sh.walls):
        out.update({'w:%d:%s' % (i, k): num(getattr(w, k)) for k in ('imp_n', 'imp_t', 'fn', 'ft', 'ncontact', 'work')
                    if hasattr(w, 'fn')})
    return out


def _blocks(s):
    return [{q: getattr(b, q).cpu().numpy() for q in ELEM if isinstance(getattr(b, q, None), torch.Tensor)}
            for b in s.model.blocks]


def _setup(device):
    torch.set_default_dtype(torch.float64)
    if torch.device(device).type == 'cuda':
        from crashproof.explicit.determinism import set_deterministic
        set_deterministic(True)


def one(case, device='cpu'):
    r"""The case in one process: ``{key: array}``"""
    _setup(device)
    name, kind = case.split('/')
    mk, n = MODELS[name]
    m = mk() if kind == 'torch' else _fuse(mk())
    s = CrashSolver(m, device=device, device_time=kind == 'dev')
    return _run(s, n, lambda s: {q: getattr(s, q).cpu().numpy().copy() for q in NODAL}, _blocks, lambda s: dict(s.E))


def job(rank, cases, out, device='cpu'):
    r"""The cases in this process of a group; process 0 writes ``out/<case>_<nprocs>.npz``"""
    from crashproof.explicit.distributed import DistributedSolver
    dev = device
    if device == 'cuda':
        dev = 'cuda:%d' % (rank % torch.cuda.device_count())
    _setup(dev)
    for case in cases:
        name, kind = case.split('/')
        mk, n = MODELS[name]
        s = DistributedSolver(mk(), device=dev, fuse=kind != 'torch', device_time=kind == 'dev')
        r = _run(s, n, lambda s: s.gather_nodal(NODAL), lambda s: s.gather_elements(ELEM), lambda s: s.energies())
        if rank == 0:
            r['info'] = np.array([s.dec.iface.sum(), len(s.dec.ent_node)] + list(s.dec.sizes))
            np.savez(os.path.join(out, '%s_%d.npz' % (case.replace('/', '-'), s.size)), **r)


def compare(a, b):
    r"""``(arrays, arrays that differ, {key: largest relative difference})`` of two results; the
    energies (``E@``) are only in the dict"""
    n, bad, rel = 0, 0, {}
    for k in sorted(set(a) - {'info'}):
        if k not in b:
            raise KeyError(k)
        x, y = np.asarray(a[k]), np.asarray(b[k])
        if x.shape != y.shape:
            raise ValueError('%s: %s %s' % (k, x.shape, y.shape))
        if not k.startswith('E@'):
            n += 1
            # == : +0 and -0 are the same number
            if np.array_equal(x, y):
                continue
            bad += 1
        x, y = x.astype(float), y.astype(float)
        q = k.split('@')[0]
        # parts of the internal energy are compared with it (zero but for round-off in an elastic block)
        z = a[q.rsplit(':', 1)[0] + ':eint'] if q.endswith((':edis', ':edmd', ':ehg')) else x
        # tangential wall forces with the normal ones (round-off on a wall without friction)
        z = a[q[:-1] + 'n'] if q.startswith('w:') and q.endswith(('ft', 'imp_t')) else z
        d = np.abs(x - y).max() / max(np.abs(z).max(), 1e-300)
        rel[q] = max(rel.get(q, 0.), float(d))
    return n, bad, rel


def deleted(r):
    return ['%d/%d' % ((~r[k]).sum(), len(r[k])) for k in sorted(r) if k.endswith(':active')]


def main():
    from crashproof.explicit.distributed import spawn
    ap = argparse.ArgumentParser()
    ap.add_argument('cases', nargs='*')
    ap.add_argument('--nprocs', type=int, nargs='+', default=[2, 4])
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--backend', default='gloo')
    ap.add_argument('--threads', type=int, default=1)
    a = ap.parse_args()
    cases = a.cases or CASES
    torch.set_num_threads(a.threads)
    t0 = time.time()
    ref = {c: one(c, a.device) for c in cases}
    print('one process: %.0f s' % (time.time() - t0), flush=True)
    worst = 0
    with tempfile.TemporaryDirectory() as tmp:
        for n in a.nprocs:
            spawn(job, n, (cases, tmp, a.device), backend=a.backend, threads=a.threads)
            print('%d processes: %.0f s' % (n, time.time() - t0), flush=True)
        for c in cases:
            for n in a.nprocs:
                r = dict(np.load(os.path.join(tmp, '%s_%d.npz' % (c.replace('/', '-'), n))))
                na, nb, rel = compare(ref[c], r)
                worst += nb
                e = rel.pop('E', 0.)
                top = sorted(rel.items(), key=lambda q: -q[1])[:3]
                print('%-14s %d processes: %3d arrays, %3d differ%s; energies %.1e; deleted %s; interface nodes, '
                      'corners, elements %s' % (c, n, na, nb, ''.join(', %s %.1e' % q for q in top), e,
                                                ' '.join(deleted(r)), r['info'].tolist()), flush=True)
    print('device %s, backend %s, %d threads: %s' % (a.device, a.backend, a.threads,
                                                     'all bitwise equal' if not worst else '%d arrays differ' % worst))


if __name__ == '__main__':
    main()
