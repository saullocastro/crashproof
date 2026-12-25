r"""Time per increment of the line elements, torch against compiled, in a frame and in a spot-welded tube.

Units kg, mm, ms (kN, GPa). Two models:

* ``frame``: space frame of about ``--elements`` line elements (columns and girders on a square grid, each member
  divided in four elements; trusses and axial springs: one element per member, with diagonals), clamped at the bottom,
  moving sideways at 20 mm/ms plus a random part of up to 10 mm/ms. One block of the kind ``--kind``.
* ``tube``: hat section with a closing plate (ShellQEPH, plastic), clamped at the bottom, the top nodes with added
  mass moving down at 10 mm/ms, a compiled TYPE25 contact between hat and plate, and spot welds of the kind ``--kind``
  between the flanges and the plate at every ``--pitch``-th row of nodes (``none``: no welds). Shells and contact are
  compiled in every run.

Every run makes ``--warm`` increments, then ``--repeat`` times ``--steps`` increments. Printed are the smallest mean
time per increment, the part of it in the line block (``--profile``, CPU only: its ``forces`` and time step), and the
internal energy at the end as a check that the runs agree.

    ~/bin/pyfex verif/crash/fused/time_lines.py frame --kind beam_pl truss_pl --elements 2000 10000
        [--device cpu|cuda] [--modes torch compiled device graph]
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
from crashproof.explicit.beam import Beam  # noqa: E402
from crashproof.explicit.beam_sections import radioss_section  # noqa: E402
from crashproof.explicit.contact import Surface, Type25  # noqa: E402
from crashproof.explicit.determinism import set_deterministic  # noqa: E402
from crashproof.explicit.fibre_beam import FibreBeam  # noqa: E402
from crashproof.explicit.fused_contact import fuse_contacts  # noqa: E402
from crashproof.explicit.fused_shell import fuse_model  # noqa: E402
from crashproof.explicit.model import CrashModel, Prescribed  # noqa: E402
from crashproof.explicit.plane_stress import J2JohnsonCookPlaneStress, JohnsonCookHardening  # noqa: E402
from crashproof.explicit.shell4 import ShellQEPH  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402
from crashproof.explicit.spring import Spring4, Spring13, SpringLaw  # noqa: E402
from crashproof.explicit.truss import Truss  # noqa: E402

E, NU, RHO = 210., 0.3, 7.85e-6


def line_block(kind, conn, b, length):
    r"""Block of line elements of ``kind`` with a square section of side ``b``; ``length``: that of an element"""
    A, I, J = b * b, b ** 4 / 12., 0.141 * b ** 4
    sec = (A, I, I, J, E, NU, RHO)
    jc = JohnsonCookHardening(0.3, 0.5, 0.4)
    pl = dict(yield_a=0.3, hard_b=0.5, hard_n=0.4)
    if kind == 'beam_el':
        return Beam(conn, *sec)
    if kind == 'beam_pl':
        return Beam(conn, *sec, **pl)
    if kind == 'beam_b31':
        return Beam(conn, *sec, df=1e-30, shear_factors=(0.85, 0.85), scf=0.25, twist_axial='average')
    if kind == 'beam_rel':
        r = np.zeros((len(conn), 2, 3), bool)
        r[::10, 0, 1:] = True
        return Beam(conn, *sec, release=r)
    if kind == 'truss_el':
        return Truss(conn, A, E, NU, RHO)
    if kind == 'truss_pl':
        return Truss(conn, A, E, NU, RHO, jc)
    if kind in ('fibre_el', 'fibre_pl'):
        return FibreBeam(conn, radioss_section(1, 3, (b, b)), E, NU, RHO, jc if kind == 'fibre_pl' else None, scf=0.,
                         df=0.01, rotary_inertia='radioss')
    m, G = RHO * A * length, E / (2. * (1. + NU))
    curve = (np.array([-1., -0.01, 0., 0.01, 1.]) * length, 0.3 * A * np.array([-1.5, -1., 0., 1., 1.5]))
    ax = SpringLaw(K=E * A / length, fct=curve, H=1)
    if kind == 'spring4':
        return Spring4(conn, m, ax)
    if kind == 'spring13':
        lin = [SpringLaw(K=k / length) for k in (G * A, G * A, G * J, E * I, E * I)]
        return Spring13(conn, m, m * b * b / 6. + m * length ** 2 / 12., [ax] + lin)
    raise ValueError(kind)


def frame(kind, ne, seed=0):
    r"""Space frame of about ``ne`` elements (module docstring)"""
    truss = kind.startswith(('truss', 'spring4'))
    sub = 1 if truss else 4
    a = 400.
    n = max(2, int(round((ne / ((6 if truss else 3) * sub)) ** (1. / 3.))))
    ids = np.arange((n + 1) ** 3).reshape(n + 1, n + 1, n + 1)          # [k, j, i]
    X = np.stack(np.meshgrid(*[np.arange(n + 1.) * a] * 3, indexing='ij')[::-1], 3).reshape(-1, 3)
    pair = lambda p, q: np.c_[p.ravel(), q.ravel()]
    mem = [pair(ids[:-1], ids[1:]), pair(ids[1:, :, :-1], ids[1:, :, 1:]), pair(ids[1:, :-1], ids[1:, 1:])]
    if truss:
        mem += [pair(ids[:-1, :, :-1], ids[1:, :, 1:]), pair(ids[:-1, :-1], ids[1:, 1:]),
                pair(ids[1:, :-1, :-1], ids[1:, 1:, 1:])]
    mem = np.vstack(mem)
    chain = [mem[:, 0]]
    for s in range(1, sub):
        chain.append(len(X) + np.arange(len(mem)))
        X = np.vstack((X, X[mem[:, 0]] + (X[mem[:, 1]] - X[mem[:, 0]]) * s / sub))
    chain.append(mem[:, 1])
    conn = np.vstack([np.c_[p, q] for p, q in zip(chain[:-1], chain[1:])])
    rng = np.random.default_rng(seed)
    X = X + rng.uniform(-1., 1., X.shape)                               # no two elements alike
    base = np.nonzero(X[:, 2] < 2.)[0]
    v0 = np.zeros_like(X)
    v0[:, :2] = X[:, 2:] / X[:, 2].max() * [20., 5.]
    v0 += rng.uniform(-10., 10., X.shape)                               # part of the elements yields at once
    v0[base] = 0.
    return CrashModel(X0=X, rot=None if truss else np.ones(len(X), bool), blocks=[line_block(kind, conn, 20., a / sub)],
                      prescribed=[Prescribed(base, (0, 1, 2) if truss else (0, 1, 2, 3, 4, 5))], v0=v0, T=1e3,
                      dt_factor=0.9)


def tube(kind, pitch=4, size=4., height=400.):
    r"""Spot-welded hat section (module docstring); ``size``: edge of the shells, ``pitch``: rows between the welds"""
    t, gap = 1.5, 1.6
    n = lambda w: max(2, int(round(w / size)))
    seg = lambda p, q, k: np.linspace(p, q, k + 1)[:-1]
    nf, nh, nw, nz = n(20.), n(60.), n(80.), n(height)                  # flange, wall, web, rows
    P = [(-60., gap), (-40., gap), (-40., 60. + gap), (40., 60. + gap), (40., gap), (60., gap)]
    hat = np.vstack([seg(P[i], P[i + 1], k) for i, k in enumerate((nf, nh, nw, nh, nf))] + [np.array(P[-1:])])
    P = [(-60., 0.), (-40., 0.), (40., 0.), (60., 0.)]
    plate = np.vstack([seg(P[i], P[i + 1], k) for i, k in enumerate((nf, nw, nf))] + [np.array(P[-1:])])
    z = np.linspace(0., height, nz + 1)
    X, conns, off = [], [], 0
    for pts in (hat, plate):
        ids = off + np.arange(len(pts) * (nz + 1)).reshape(nz + 1, -1)
        X.append(np.c_[np.tile(pts, (nz + 1, 1)), np.repeat(z, len(pts))])
        conns.append(np.stack((ids[:-1, :-1], ids[:-1, 1:], ids[1:, 1:], ids[1:, :-1]), 2).reshape(-1, 4))
        off += ids.size
    X, n1, mid = np.vstack(X), len(X[0]), nf // 2
    rows = np.arange(1, nz, pitch)
    w = np.vstack([np.c_[rows * len(hat) + i, n1 + rows * len(plate) + j]
                   for i, j in ((mid, mid), (len(hat) - 1 - mid, len(plate) - 1 - mid))])
    steel = [J2JohnsonCookPlaneStress(E, NU, RHO, JohnsonCookHardening(0.3, 0.5, 0.4)) for _ in conns]
    blocks = [ShellQEPH(c, t, s, N=5) for c, s in zip(conns, steel)]
    if kind != 'none':
        blocks.append(line_block(kind, w, 5., gap))
    k = E / (3. * (1. - 2. * NU)) * t
    con = Type25(Surface(conns[0], thick=t, kseg=k), Surface(conns[1], thick=t, kseg=k))
    top, bot = np.nonzero(X[:, 2] > height - 1e-6)[0], np.nonzero(X[:, 2] < 1e-6)[0]
    v0, am = np.zeros_like(X), np.zeros(len(X))
    v0[:, 2] = -10. * X[:, 2] / height
    am[top] = 50. / len(top)
    return CrashModel(X0=X, rot=np.ones(len(X), bool), blocks=blocks, contacts=[con], added_mass=am,
                      prescribed=[Prescribed(bot, (0, 1, 2, 3, 4, 5)), Prescribed(top, (0, 1, 3, 4, 5))], v0=v0, T=1e3,
                      dt_factor=0.9)


def fuse_rest(m):
    r"""Switch everything except the line elements to the compiled versions; returns the line blocks"""
    blocks = m.blocks
    m.blocks = [b for b in blocks if isinstance(b, ShellQEPH)]
    fuse_model(m, strict=True)
    m.blocks = blocks
    fuse_contacts(m)
    return [b for b in blocks if not isinstance(b, ShellQEPH)]


class Clock:
    r"""Time spent in ``forces`` and ``stable_dt_current`` of a block"""

    def __init__(self, b):
        self.t = 0.
        for name in ('forces', 'stable_dt_current'):
            if hasattr(b, name):
                setattr(b, name, self.wrap(getattr(b, name)))

    def wrap(self, f):
        def g(*a):
            t = time.perf_counter()
            r = f(*a)
            self.t += time.perf_counter() - t
            return r
        return g


def run(model, mode, device, steps, warm, repeat, profile):
    r"""ms per increment, ms of the line block (``profile``), internal energy, line elements, elements"""
    lines = fuse_rest(model)
    if mode != 'torch':
        fuse_model(model, strict=True)
    s = CrashSolver(model, device=device, device_time=mode in ('device', 'graph'), cuda_graph=mode == 'graph')
    sync = torch.cuda.synchronize if device == 'cuda' else (lambda: None)
    for _ in range(warm):
        s.step()
    ck = Clock(lines[0]) if profile and lines else None
    best, share = np.inf, np.nan
    for _ in range(repeat):
        if ck:
            ck.t = 0.
        sync()
        t = time.perf_counter()
        for _ in range(steps):
            s.step()
        sync()
        t = (time.perf_counter() - t) / steps * 1e3
        if t < best:
            best, share = t, ck.t / steps * 1e3 if ck else np.nan
    return best, share, s.E['ALLIE'], lines[0].ne if lines else 0, sum(b.ne for b in model.blocks)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('model', choices=('frame', 'tube'))
    ap.add_argument('--kind', nargs='+', default=['beam_pl'])
    ap.add_argument('--elements', nargs='+', type=int, default=[2000, 10000])
    ap.add_argument('--pitch', nargs='+', type=int, default=[4])
    ap.add_argument('--size', type=float, default=4.)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--modes', nargs='+', default=['torch', 'compiled'], help='torch, compiled, device, graph')
    ap.add_argument('--steps', type=int, default=50)
    ap.add_argument('--warm', type=int, default=20)
    ap.add_argument('--repeat', type=int, default=3)
    ap.add_argument('--profile', action='store_true')
    a = ap.parse_args()
    set_deterministic(True)
    print('%s, %s, %d threads' % (a.model, a.device, torch.get_num_threads()))
    for kind in a.kind:
        for q in a.elements if a.model == 'frame' else a.pitch:
            ref = None
            for mode in a.modes:
                m = frame(kind, q) if a.model == 'frame' else tube(kind, q, a.size)
                x, y, ie, nl, ne = run(m, mode, a.device, a.steps, a.warm, a.repeat, a.profile)
                ref = ref or x
                print('%-9s %6d lines of %6d elements  %-9s %8.3f ms  lines %8.3f ms  %5.1fx  ALLIE %.10e'
                      % (kind, nl, ne, mode, x, y, ref / x, ie), flush=True)
