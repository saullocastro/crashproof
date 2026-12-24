r"""Compiled solid blocks (:mod:`crashproof.explicit.fused_solid`) against the torch blocks.

Each case is run twice with :class:`~crashproof.explicit.solver.CrashSolver` (same model, torch
blocks / compiled blocks) for at most ``--n`` increments; printed: the largest relative
difference ``max |fused - torch| / max(max |torch|, floor)`` over the run of the displacements,
velocities, reactions, energies (ALLIE, ALLHG, ALLKE, ALLWK, ALLVD, ALLDMD and the plastic
dissipation) and time steps, and at the end of the states of the blocks (Hex8R: ``sig``,
``sig_loc``, ``sv`` per column, ``hgs``, ``eint``, ``ehg``, ``evd``, ``edis``, ``V``,
``active``; Cohesive8: ``delta``, ``trac``, ``kappa``, ``D``, ``failed``, ``active``,
``eint``, ``ese``, ``S``).

Floors for quantities that stay near zero: dissipated energies (``edis``, ``ALLPD``,
``ALLDMD``) the
largest internal energy (the dissipation of elastic points is the round-off of a difference of
nearly equal numbers), stresses ``1e-6 E``, hourglass state ``1e-6 E
L`` (physical) or ``1e-6 E L^2`` (stiffness), separations ``1e-6 TN / EN``, tractions ``1e-6
TN``, state variables ``1e-9`` (plastic strain) and ``1e-6`` of the largest value over the
run otherwise; velocities ``1e-6`` of the largest velocity over the run.

    python verif/crash/fused/check_solid.py [names ...] [--n 400] [--device cpu] [--timing]

Cases: single Hex8R elements (distorted, stretched and sheared by a prescribed velocity of the
top face) per material and option (``h1_*``), multi-element Hex8R cantilevers (``cant_*``),
single Cohesive8 elements opened in mode I, II and mixed mode to complete decohesion with
unloading (``c1_*``), a solid double cantilever beam with a cohesive interface (``dcb_*``) and
a bonded plate (``plate``, also the timing model with ``--timing``).
"""
import argparse
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, ROOT)

from crashproof.explicit.model import CrashModel, Prescribed, Amplitude  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402
from crashproof.explicit.hex8r import Hex8R, ElasticSolid  # noqa: E402
from crashproof.explicit.foam import Hex8RAxes  # noqa: E402
from crashproof.explicit.cohesive import Cohesive8, BilinearTractionSeparation  # noqa: E402
from crashproof.explicit.tshell import TShell8  # noqa: E402
from crashproof.explicit.tetpenta import Tet4, Tet10M, Penta6, _PointSolid, box_mesh  # noqa: E402
from crashproof.explicit.solid_materials import J2JohnsonCookSolid  # noqa: E402
from crashproof.explicit.plane_stress import JohnsonCookHardening, AdiabaticHeating  # noqa: E402
from crashproof.explicit.hyperelastic import neo_hooke, mooney_rivlin  # noqa: E402
from crashproof.explicit.ductile import (DuctileDamage, DuctileInitiation, ShearInitiation,  # noqa: E402
                                         JohnsonCookInitiation, DamageEvolution, ductile_material)
from crashproof.explicit.tabulated import TabulatedHardening, TabulatedJ2Solid  # noqa: E402
from crashproof.explicit import fused_solid  # noqa: E402
from crashproof.hex8 import NXI, NETA, NZETA  # noqa: E402

E, NU, RHO = 210000., 0.3, 7.85e-9          # steel, mm tonne s
XI = np.stack((NXI, NETA, NZETA), 1)
BOX = (XI + 1.) / 2.
DIST = BOX + 0.08 * np.random.default_rng(3).standard_normal(BOX.shape)


def mesh(nx, ny, nz, size=(1., 1., 1.), z0=0.):
    r"""Structured hexahedra: nodes (nn, 3), connectivity (ne, 8), node index function"""
    xs, ys, zs = (np.linspace(0, s, n + 1) for s, n in zip(size, (nx, ny, nz)))
    idx = lambda i, j, k: (k * (ny + 1) + j) * (nx + 1) + i
    X = np.array([[x, y, z + z0] for z in zs for y in ys for x in xs])
    conn = [[idx(i, j, k), idx(i + 1, j, k), idx(i + 1, j + 1, k), idx(i, j + 1, k),
             idx(i, j, k + 1), idx(i + 1, j, k + 1), idx(i + 1, j + 1, k + 1), idx(i, j + 1, k + 1)]
            for k in range(nz) for j in range(ny) for i in range(nx)]
    return X, np.array(conn), idx


def jc(**kw):
    p = dict(a=300., b=500., n=0.3)
    p.update(kw)
    return JohnsonCookHardening(**p)


def tab(nrate=1, **kw):
    ep = np.array([0., 0.02, 0.1, 0.3])
    curves = [(ep, (300. + 400. * ep ** 0.4 * (1 + 0.1 * k)) * 1.) for k in range(nrate)]
    rates = None if nrate == 1 else list(10. ** np.arange(nrate))
    return TabulatedHardening(curves, rates=rates, **kw)


MATS = {
    'el': lambda: ElasticSolid(E, NU, RHO),
    'jc': lambda: J2JohnsonCookSolid(E, NU, RHO, jc()),
    'jclin': lambda: J2JohnsonCookSolid(E, NU, RHO, jc(), return_mapping='linearised'),
    'jchypo': lambda: J2JohnsonCookSolid(E, NU, RHO, jc(), pressure='hypo'),
    'jcn1': lambda: J2JohnsonCookSolid(E, NU, RHO, jc(n=1., b=1000., sig_max=420.)),
    'jcvp1': lambda: J2JohnsonCookSolid(E, NU, RHO, jc(c=0.02, eps_dot0=1., vp=1)),
    'jcvp2': lambda: J2JohnsonCookSolid(E, NU, RHO, jc(c=0.02, eps_dot0=1., vp=2, fcut=2e5)),
    'jcvp3': lambda: J2JohnsonCookSolid(E, NU, RHO, jc(c=0.02, eps_dot0=1., vp=3, icc=2, sig_max=500.)),
    'jcero': lambda: J2JohnsonCookSolid(E, NU, RHO, jc(eps_max=0.05)),
    'tab1': lambda: TabulatedJ2Solid(E, NU, RHO, tab()),
    'tab3': lambda: TabulatedJ2Solid(E, NU, RHO, tab(3, fcut=2e5)),
    'tab3log': lambda: TabulatedJ2Solid(E, NU, RHO, tab(3, log_interp=True, vp=1, fcut=1e5)),
    'tabero': lambda: TabulatedJ2Solid(E, NU, RHO, tab(eps_max=0.05), return_mapping='linearised'),
    # adiabatic heating and thermal softening (cp of steel; m = 1 and 0.8)
    'jcth': lambda: J2JohnsonCookSolid(E, NU, RHO, jc(m=1., t_melt=1800., t_ref=293.),
                                       thermal=AdiabaticHeating(293., cp=4.5e8)),
    'jcth_vp1': lambda: J2JohnsonCookSolid(E, NU, RHO, jc(c=0.02, vp=1, m=0.8, t_melt=1000., t_ref=293.),
                                           thermal=AdiabaticHeating(400., rho_cp=2., eta=0.9),
                                           return_mapping='linearised'),
    # FailureMaterial with ductile damage (Abaqus *DAMAGE INITIATION / *DAMAGE EVOLUTION)
    'duc': lambda: ductile_material(J2JohnsonCookSolid(E, NU, RHO, jc()), DuctileDamage(
        [(DuctileInitiation([(0.06, -0.33), (0.04, 0.33), (0.03, 1.)]), DamageEvolution('displacement', 0.02))])),
    'duc_rate_exp': lambda: ductile_material(TabulatedJ2Solid(E, NU, RHO, tab(3, fcut=2e5)), DuctileDamage(
        [(DuctileInitiation([(0.06, -0.33, 0.), (0.04, 0.33, 0.), (0.08, -0.33, 100.), (0.05, 0.5, 100.)]),
          DamageEvolution('displacement', 0.03, 'exponential', alpha=2.))], dmax=0.95)),
    'shear_energy': lambda: ductile_material(J2JohnsonCookSolid(E, NU, RHO, jc()), DuctileDamage(
        [(ShearInitiation([(0.08, 1.4), (0.05, 2.), (0.04, 3.)], ks=0.3), DamageEvolution('energy', 5.))])),
    'jcd_multi': lambda: ductile_material(J2JohnsonCookSolid(E, NU, RHO, jc(c=0.01, vp=3)), DuctileDamage(
        [(JohnsonCookInitiation(0.02, 0.05, -1.5, 0.01, eps_dot0=1.), DamageEvolution('energy', 3., 'exponential')),
         (DuctileInitiation([(0.07, 0.)]), None),
         (ShearInitiation([(0.05, 1.7)], ks=0.1), DamageEvolution('displacement', 0.04))],
        combination='multiplicative', viscosity=2e-6)),
    'duc_th': lambda: ductile_material(J2JohnsonCookSolid(E, NU, RHO, jc(m=1., t_melt=1800., t_ref=293.),
                                                          thermal=AdiabaticHeating(293., cp=4.5e8)),
                                       DuctileDamage([(JohnsonCookInitiation(0.03, 0.04, -1.2, 0., 2., t_melt=1800.,
                                                                             t_ref=293.),
                                                       DamageEvolution('displacement', 0.02))])),
    # Neo-Hooke and Mooney-Rivlin rubber (MPa, tonne/mm^3)
    'nh': lambda: neo_hooke(0.5, 0.02, 1.1e-9),
    'mr': lambda: mooney_rivlin(0.4, 0.1, 0.01, 1.1e-9),
    'duc_nodel': lambda: ductile_material(J2JohnsonCookSolid(E, NU, RHO, jc()), DuctileDamage(
        [(DuctileInitiation([(0.04, 0.)]), DamageEvolution('energy', 2.))], dmax=0.9, delete=False)),
}


def law(**kw):
    p = dict(EN=1e5, TN=30., TS=40., GIC=0.5, GIIC=1.0, eta=2.)
    p.update(kw)
    return BilinearTractionSeparation(**p)


# ------------------------------------------------------------------------------------------
def case_h1(mat='el', vel=(3e3, 1.5e3, 6e3), T=6e-5, v0=200., X=DIST, **kw):
    r"""One distorted element, bottom face fixed, top face at a constant velocity, random initial
    velocities of the top nodes (hourglass modes)"""
    def build(fused):
        blk = (fused_solid.FusedHex8R if fused else Hex8R)(np.arange(8)[None], MATS[mat](), **kw)
        rng = np.random.default_rng(7)
        v0a = np.zeros((8, 3))
        v0a[4:] = v0 * rng.standard_normal((4, 3))
        pres = [Prescribed(np.arange(4), (0, 1, 2)),
                Prescribed(np.arange(4, 8), (0, 1, 2), 'velocity', np.tile(vel, (4, 1)))]
        return CrashModel(X0=X.copy(), blocks=[blk], prescribed=pres, T=T, v0=v0a, dt_factor=0.9)
    return build


def case_cant(mat='el', nx=10, ny=2, nz=2, T=4e-5, v=1.5e4, **kw):
    r"""Cantilever 10 x 2 x 2 mm (distorted interior nodes), clamped at x = 0, tip velocity
    impulse in z (and y)"""
    X, conn, idx = mesh(nx, ny, nz, (10., 2., 2.))
    rng = np.random.default_rng(5)
    inner = (X[:, 0] > 0) & (X[:, 0] < 10)
    X[inner] += 0.04 * rng.standard_normal((int(inner.sum()), 3))
    fix = np.nonzero(X[:, 0] == 0.)[0]
    tip = np.nonzero(X[:, 0] == 10.)[0]

    def build(fused):
        blk = (fused_solid.FusedHex8R if fused else Hex8R)(conn, MATS[mat](), **kw)
        amp = Amplitude('table', t=np.array([0., T / 4, T / 2, T]), f=np.array([0., 1., 0., 0.]))
        pres = [Prescribed(fix, (0, 1, 2)),
                Prescribed(tip, (1, 2), 'velocity', np.tile([0.3 * v, v], (len(tip), 1)), amp)]
        return CrashModel(X0=X.copy(), blocks=[blk], prescribed=pres, T=T, dt_factor=0.9)
    return build


def case_ts1(mat='el', vel=(3e3, 1.5e3, 2e3), T=3e-5, v0=200., **kw):
    r"""One distorted thin solid-shell element (2 x 1.5 x 0.3 mm), bottom face fixed, top face
    at a constant velocity, random initial velocities of the top nodes"""
    X = BOX * np.array([2., 1.5, 0.3]) + 0.02 * np.random.default_rng(4).standard_normal(BOX.shape)

    def build(fused):
        blk = (fused_solid.FusedTShell8 if fused else TShell8)(np.arange(8)[None], MATS[mat](), **kw)
        rng = np.random.default_rng(7)
        v0a = np.zeros((8, 3))
        v0a[4:] = v0 * rng.standard_normal((4, 3))
        pres = [Prescribed(np.arange(4), (0, 1, 2)),
                Prescribed(np.arange(4, 8), (0, 1, 2), 'velocity', np.tile(vel, (4, 1)))]
        return CrashModel(X0=X.copy(), blocks=[blk], prescribed=pres, T=T, v0=v0a, dt_factor=0.9)
    return build


def case_tsc(mat='el', T=1.5e-4, v=4e3, **kw):
    r"""Solid-shell cantilever strip 20 x 4 x 0.5 mm (10 x 2 x 1 elements, distorted interior
    nodes), clamped at x = 0, tip velocity impulse in z (bending, twist)"""
    X, conn, idx = mesh(10, 2, 1, (20., 4., 0.5))
    rng = np.random.default_rng(6)
    inner = (X[:, 0] > 0) & (X[:, 0] < 20)
    X[inner, :2] += 0.1 * rng.standard_normal((int(inner.sum()), 2))
    fix = np.nonzero(X[:, 0] == 0.)[0]
    tip = np.nonzero(X[:, 0] == 20.)[0]

    def build(fused):
        blk = (fused_solid.FusedTShell8 if fused else TShell8)(conn, MATS[mat](), **kw)
        amp = Amplitude('table', t=np.array([0., T / 4, T / 2, T]), f=np.array([0., 1., 0., 0.]))
        vz = np.where(X[tip, 1] > 2., 1., 0.6)[:, None] * np.array([[0.1, 1.]]) * v
        pres = [Prescribed(fix, (0, 1, 2)), Prescribed(tip, (1, 2), 'velocity', vz, amp)]
        return CrashModel(X0=X.copy(), blocks=[blk], prescribed=pres, T=T, dt_factor=0.9)
    return build


KUHN = ((0, 1, 2, 6), (0, 2, 3, 6), (0, 3, 7, 6), (0, 7, 4, 6), (0, 4, 5, 6), (0, 5, 1, 6))


def tets_of(X, conn):
    r"""Six tetrahedra per hexahedron (Kuhn split along the diagonal 1-7), positive volumes"""
    out = []
    for h in conn:
        for t in KUHN:
            q = [h[i] for i in t]
            d = np.linalg.det(np.array([X[q[k]] - X[q[0]] for k in (1, 2, 3)]))
            out.append(q if d > 0 else [q[0], q[2], q[1], q[3]])
    return np.array(out)


def case_t1(mat='el', vel=(3e3, 1.5e3, 6e3), T=5e-5, **kw):
    r"""One distorted tetrahedron, three nodes fixed, the fourth at a constant velocity"""
    X = np.array([[0., 0., 0.], [1.1, 0.1, 0.], [0.2, 0.9, 0.05], [0.3, 0.25, 0.95]])

    def build(fused):
        blk = (fused_solid.FusedTet4 if fused else Tet4)(np.arange(4)[None], MATS[mat](), **kw)
        pres = [Prescribed(np.arange(3), (0, 1, 2)), Prescribed(np.array([3]), (0, 1, 2), 'velocity',
                                                                np.array([vel]))]
        return CrashModel(X0=X.copy(), blocks=[blk], prescribed=pres, T=T, dt_factor=0.9)
    return build


def case_tcant(mat='el', T=4e-5, v=1.5e4, **kw):
    r"""Tetrahedral cantilever 10 x 2 x 2 mm (10 x 2 x 2 hexahedra split in six), clamped at
    x = 0, tip velocity impulse"""
    X, hconn, _ = mesh(10, 2, 2, (10., 2., 2.))
    rng = np.random.default_rng(5)
    inner = (X[:, 0] > 0) & (X[:, 0] < 10)
    X[inner] += 0.04 * rng.standard_normal((int(inner.sum()), 3))
    conn = tets_of(X, hconn)
    fix = np.nonzero(X[:, 0] == 0.)[0]
    tip = np.nonzero(X[:, 0] == 10.)[0]

    def build(fused):
        blk = (fused_solid.FusedTet4 if fused else Tet4)(conn, MATS[mat](), **kw)
        amp = Amplitude('table', t=np.array([0., T / 4, T / 2, T]), f=np.array([0., 1., 0., 0.]))
        pres = [Prescribed(fix, (0, 1, 2)),
                Prescribed(tip, (1, 2), 'velocity', np.tile([0.3 * v, v], (len(tip), 1)), amp)]
        return CrashModel(X0=X.copy(), blocks=[blk], prescribed=pres, T=T, dt_factor=0.9)
    return build


PCLS = {'tet4': Tet4, 'tet10': Tet10M, 'penta6': Penta6}


def _pcls(kind, fused):
    c = PCLS[kind]
    if not fused:
        return c
    return {Tet4: fused_solid.FusedTet4, Tet10M: fused_solid.FusedTet10M, Penta6: fused_solid.FusedPenta6}[c]


def case_pblk(kind, mat='el', n=(2, 2, 2), vel=(3e3, 1.5e3, 6e3), T=5e-5, v0=200., mk=None, **kw):
    r"""Cube of 1 mm (``n`` cells of Tet4, Tet10M or Penta6), interior and mid-edge nodes
    displaced at random, bottom fixed, top at a constant velocity, random initial velocities"""
    X, conn = box_mesh(*n, (1., 1., 1.), 'penta6' if kind == 'penta6' else kind)
    rng = np.random.default_rng(11)
    top, bot = np.isclose(X[:, 2], 1.), np.isclose(X[:, 2], 0.)
    free = ~(top | bot)
    X[free] += 0.05 * rng.standard_normal((int(free.sum()), 3)) / max(n)
    v0a = v0 * rng.standard_normal(X.shape)
    v0a[bot | top] = 0.
    mfac = MATS[mat] if mk is None else mk

    def build(fused):
        blk = _pcls(kind, fused)(conn, mfac(), **kw)
        pres = [Prescribed(np.nonzero(bot)[0], (0, 1, 2)),
                Prescribed(np.nonzero(top)[0], (0, 1, 2), 'velocity', np.tile(vel, (int(top.sum()), 1)))]
        return CrashModel(X0=X.copy(), blocks=[blk], prescribed=pres, T=T, v0=v0a.copy(), dt_factor=0.9)
    return build


def case_pcant(kind, mat='el', T=4e-5, v=1.5e4, mk=None, **kw):
    r"""Cantilever 10 x 2 x 2 mm of Tet4 / Tet10M / Penta6 (10 x 2 x 2 cells), clamped at x = 0,
    tip velocity impulse"""
    X, conn = box_mesh(10, 2, 2, (10., 2., 2.), 'penta6' if kind == 'penta6' else kind)
    rng = np.random.default_rng(5)
    inner = (X[:, 0] > 0) & (X[:, 0] < 10)
    X[inner] += 0.04 * rng.standard_normal((int(inner.sum()), 3))
    fix = np.nonzero(X[:, 0] == 0.)[0]
    tip = np.nonzero(X[:, 0] == 10.)[0]
    mfac = MATS[mat] if mk is None else mk

    def build(fused):
        blk = _pcls(kind, fused)(conn, mfac(), **kw)
        amp = Amplitude('table', t=np.array([0., T / 4, T / 2, T]), f=np.array([0., 1., 0., 0.]))
        pres = [Prescribed(fix, (0, 1, 2)),
                Prescribed(tip, (1, 2), 'velocity', np.tile([0.3 * v, v], (len(tip), 1)), amp)]
        return CrashModel(X0=X.copy(), blocks=[blk], prescribed=pres, T=T, dt_factor=0.9)
    return build


def _charlen(name, src, current=True):
    r"""Material factory of MATS[name] (a ductile FailureMaterial) with ``charlen_source`` and
    ``charlen_current`` set"""
    def f():
        m = MATS[name]()
        m.charlen_source, m.charlen_current = src, current
        return m
    return f


def _with_points(name, npts):
    r"""Material factory of MATS[name] (a ductile FailureMaterial) with ``npts`` points per element"""
    from crashproof.explicit.ductile import with_points
    return lambda: with_points(MATS[name](), npts)


def _coh_elem(h=0., X=None):
    q = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0.]]) if X is None else X
    return np.vstack((q, q + [0, 0, h]))


def case_c1(angle=0., dmax=None, h=0., lawkw=None, dist=False, **kw):
    r"""One cohesive element, bottom fixed, top moved along the direction ``angle`` from the
    normal (in the x-z plane, a little y): open to 40 % of ``dmax``, close to 10 %, open to
    ``dmax`` (default 1.3 times the final separation of the direction: softening, unloading
    and reloading on the secant, complete decohesion)"""
    a = math.radians(angle)
    d = np.array([math.sin(a), 0.2 * math.sin(a), math.cos(a)])
    d = d / np.linalg.norm(d)
    if dmax is None:
        c = max(d[2], 0.)
        _, _, df, _ = law(**(lawkw or {})).closed_form([0.], c, math.sqrt(1. - c * c))
        dmax = 1.3 * df
    T = 1e-3
    q = np.array([[0, 0, 0], [1.2, 0.1, 0], [1.1, 0.9, 0.1], [-0.1, 1, 0.]]) if dist else None

    def build(fused):
        blk = (fused_solid.FusedCohesive8 if fused else Cohesive8)([list(range(8))], law(**(lawkw or {})),
                                                                     rho=1e-6, **kw)
        # displacement path 0 -> 0.4 -> 0.1 -> 1 (times dmax)
        amp = Amplitude('table', t=np.array([0., 0.25, 0.4, 1.0]) * T, f=np.array([0., 0.4, 0.1, 1.0]))
        pres = [Prescribed(np.arange(4), (0, 1, 2)),
                Prescribed(np.arange(4, 8), (0, 1, 2), 'displacement', np.tile(d * dmax, (4, 1)), amp)]
        X = _coh_elem(h, q)
        m = CrashModel(X0=X, blocks=[blk], prescribed=pres, T=T, dt_factor=0.9)
        return m
    return build


def case_dcb(nx=40, mat='el', T=2e-4, v=2e3, lawkw=None, **kw):
    r"""Solid double cantilever beam: two Hex8R arms (nx x 1 x 2 each, 40 x 2 x 1.5 mm) joined
    over x >= 10 mm by zero-thickness Cohesive8 elements; the arm tips are pulled apart at
    +-v in z (mode I, crack growth); the end x = 40 is clamped"""
    L, b, h = 40., 2., 1.5
    Xl, cl, idl = mesh(nx, 1, 2, (L, b, h), z0=-h)
    Xu, cu, idu = mesh(nx, 1, 2, (L, b, h), z0=0.)
    nl = len(Xl)
    X = np.vstack((Xl, Xu))
    conn = np.vstack((cl, cu + nl))
    xs = np.linspace(0, L, nx + 1)
    coh = [[idl(i, 0, 2), idl(i + 1, 0, 2), idl(i + 1, 1, 2), idl(i, 1, 2),
            nl + idu(i, 0, 0), nl + idu(i + 1, 0, 0), nl + idu(i + 1, 1, 0), nl + idu(i, 1, 0)]
           for i in range(nx) if xs[i] >= 10. - 1e-9]
    fix = np.nonzero(X[:, 0] == L)[0]
    tipl = np.nonzero((X[:, 0] == 0.) & (np.arange(len(X)) < nl))[0]
    tipu = np.nonzero((X[:, 0] == 0.) & (np.arange(len(X)) >= nl))[0]

    def build(fused):
        H = fused_solid.FusedHex8R if fused else Hex8R
        C = fused_solid.FusedCohesive8 if fused else Cohesive8
        blk = H(conn, MATS[mat](), **kw)
        co = C(coh, law(**(lawkw or dict(EN=2e5, TN=40., TS=40., GIC=0.2, GIIC=0.2))), rho=0.)
        amp = Amplitude('table', t=np.array([0., T / 10, T]), f=np.array([0., 1., 1.]))
        pres = [Prescribed(fix, (0, 1, 2)),
                Prescribed(tipl, (2,), 'velocity', -v, amp), Prescribed(tipu, (2,), 'velocity', v, amp)]
        return CrashModel(X0=X.copy(), blocks=[blk, co], prescribed=pres, T=T, dt_factor=0.9)
    return build


def plate_model(n=60, nz=2, size=60., tply=1., T=2e-5, v=2e4, fused=False, mat='jc', hourglass='viscous',
                device_bcs=True):
    r"""Two bonded plates (n x n x nz Hex8R each, size x size x tply mm) joined by n x n
    zero-thickness Cohesive8 elements, clamped edges, initial transverse velocity of a central
    patch of the upper plate: 2 n^2 nz hexahedra and n^2 cohesive elements (n = 60: 18,000)"""
    Xl, cl, idl = mesh(n, n, nz, (size, size, tply), z0=-tply)
    Xu, cu, idu = mesh(n, n, nz, (size, size, tply), z0=0.)
    nl = len(Xl)
    X = np.vstack((Xl, Xu))
    conn = np.vstack((cl, cu + nl))
    coh = np.array([[idl(i, j, nz), idl(i + 1, j, nz), idl(i + 1, j + 1, nz), idl(i, j + 1, nz),
                     nl + idu(i, j, 0), nl + idu(i + 1, j, 0), nl + idu(i + 1, j + 1, 0), nl + idu(i, j + 1, 0)]
                    for j in range(n) for i in range(n)])
    edge = np.nonzero((X[:, 0] == 0) | (X[:, 0] == size) | (X[:, 1] == 0) | (X[:, 1] == size))[0]
    H = fused_solid.FusedHex8R if fused else Hex8R
    C = fused_solid.FusedCohesive8 if fused else Cohesive8
    blk = H(conn, MATS[mat](), hourglass=hourglass)
    co = C(coh, law(EN=2e5, TN=40., TS=50., GIC=0.3, GIIC=0.6), rho=0.)
    v0 = np.zeros_like(X)
    c = size / 2
    patch = (np.arange(len(X)) >= nl) & (np.abs(X[:, 0] - c) < size / 6) & (np.abs(X[:, 1] - c) < size / 6)
    v0[patch, 2] = -v
    return CrashModel(X0=X, blocks=[blk, co], prescribed=[Prescribed(edge, (0, 1, 2))], T=T, v0=v0,
                      dt_factor=0.9)


def case_plate(**kw):
    return lambda fused: plate_model(n=12, T=2e-5, fused=fused, v=2e4, **kw)


CASES = {}
for m in MATS:
    CASES['h1_%s' % m] = case_h1(m)
for hg in ('viscous', 'stiffness', 'physical', 'none'):
    for su in ('corotational', 'jaumann'):
        CASES['h1_jc_%s_%s' % (hg, su)] = case_h1('jc', hourglass=hg, stress_update=su)
CASES['h1_el_phys_icpre'] = case_h1('el', hourglass='physical', icpre=True)
CASES['h1_jc_radioss'] = case_h1('jc', hourglass='viscous', gradient='centre', length='radioss')
CASES['h1_jc_abaqusbv'] = case_h1('jc', bv_form='abaqus', bulk_viscosity=(0.06, 1.2))
CASES['h1_el_fast'] = case_h1('el', vel=(2e4, 5e3, -3e4), T=4e-5, v0=2e3)   # large strain, inversion
for m in ('el', 'jc', 'tab3', 'jcero'):
    CASES['cant_%s' % m] = case_cant(m)
CASES['cant_el_phys'] = case_cant('el', hourglass='physical')
CASES['cant_jc_stiff_jaumann'] = case_cant('jc', hourglass='stiffness', stress_update='jaumann')
CASES['cant_jc_radioss'] = case_cant('jc', gradient='centre', length='radioss', hourglass='physical', icpre=True)
# plastic scaling of the hourglass stiffness (hg_plastic = 'tangent') and the current time step
for hg in ('stiffness', 'physical'):
    for su in ('corotational', 'jaumann'):
        CASES['h1_jc_%s_%s_tan' % (hg, su)] = case_h1('jc', hourglass=hg, stress_update=su, hg_plastic='tangent',
                                                       hg_min=0.05, time_step='current')
CASES['h1_tab3_physical_tan'] = case_h1('tab3', hourglass='physical', hg_plastic='tangent', time_step='current')
CASES['h1_el_physical_tan'] = case_h1('el', hourglass='physical', hg_plastic='tangent')
CASES['cant_jc_phys_tan'] = case_cant('jc', hourglass='physical', hg_plastic='tangent', hg_min=0.05,
                                      time_step='current')
CASES['cant_jc_phys_tan_radioss'] = case_cant('jc', gradient='centre', length='radioss', hourglass='physical',
                                              icpre=True, hg_plastic='tangent', time_step='current')
for nm, ang in (('I', 0.), ('II', 90.), ('mixed', 45.), ('mixed70', 70.)):
    CASES['c1_%s' % nm] = case_c1(ang)
CASES['c1_mixed_power'] = case_c1(45., lawkw=dict(mixed='power', alpha=1.5))
CASES['c1_mixed_h'] = case_c1(30., h=0.2, dist=True)
CASES['c1_mixed_initial_noframe'] = case_c1(60., h=0.2, dist=True, area='initial', frame_terms=False)
CASES['c1_mixed_ndel1'] = case_c1(45., ndel=1, dist=True, lawkw=dict(ES=5e4))
CASES['c1_compress'] = case_c1(180., dmax=0.002)
CASES['cant_jclin'] = case_cant('jclin')
CASES['cant_jchypo'] = case_cant('jchypo')
CASES['tsc_jchypo'] = case_tsc('jchypo')
CASES['plate_lin'] = case_plate(mat='jclin')
for m in ('el', 'jc', 'tab3', 'jcero'):
    CASES['ts1_%s' % m] = case_ts1(m)
CASES['ts1_jc_N1'] = case_ts1('jc', N=1)
CASES['ts1_jc_N5_radioss'] = case_ts1('jc', N=5, gradient='centre', length='radioss')
CASES['ts1_jcero_all'] = case_ts1('jcero', N=3, erosion='all', length='fb')
# TShell8 stabilisation in plasticity (hg_plastic = 'tangent' is the default since 2026-12)
CASES['ts1_jc_hgel'] = case_ts1('jc', hg_plastic='elastic')
CASES['ts1_jc_N3_hgmin'] = case_ts1('jc', N=3, hg_min=0.2)
CASES['ts1_tab3_N5_centre'] = case_ts1('tab3', N=5, gradient='centre', length='radioss')
for m in ('el', 'jc', 'tab3', 'jcero'):
    CASES['tsc_%s' % m] = case_tsc(m)
CASES['tsc_jc_N3_centre'] = case_tsc('jc', N=3, gradient='centre')
CASES['tsc_jclin_N5'] = case_tsc('jclin', N=5)
for m in ('el', 'jc', 'tab3', 'jcero', 'jchypo'):
    CASES['t1_%s' % m] = case_t1(m)
CASES['t1_jc_corot'] = case_t1('jc', stress_update='corotational')
CASES['t1_jc_radioss'] = case_t1('jc', bv_form='radioss', bulk_viscosity=(0.05, 1.1))
for m in ('el', 'jc', 'jcero'):
    CASES['tcant_%s' % m] = case_tcant(m)
CASES['tcant_jc_corot'] = case_tcant('jc', stress_update='corotational')
# Tet4 with the average nodal pressure, Tet10M, Penta6 (point-solid kernel)
for m in ('el', 'jc', 'jcero', 'tab3'):
    CASES['tblk_nodal_%s' % m] = case_pblk('tet4', m, pressure='nodal')
CASES['tblk_nodal_jc_corot'] = case_pblk('tet4', 'jc', pressure='nodal', stress_update='corotational')
CASES['t1_nodal_jc'] = case_t1('jc', pressure='nodal')
for m in ('el', 'jc', 'jcero'):
    CASES['tcant_nodal_%s' % m] = case_tcant(m, pressure='nodal')
CASES['tcant_nodal_jc_radioss'] = case_tcant('jc', pressure='nodal', bv_form='radioss', bulk_viscosity=(0.05, 1.1))
for kind, tag in (('tet10', 't10'), ('penta6', 'p6')):
    for m in ('el', 'jc', 'jcero', 'tab3', 'jchypo'):
        CASES['%sblk_%s' % (tag, m)] = case_pblk(kind, m, n=(1, 1, 1))
    CASES['%sblk_jc_corot' % tag] = case_pblk(kind, 'jc', n=(1, 1, 1), stress_update='corotational')
    CASES['%sblk_jcero_all' % tag] = case_pblk(kind, 'jcero', n=(1, 1, 1), erosion='all')
    CASES['%sblk_jc_radioss' % tag] = case_pblk(kind, 'jc', n=(1, 1, 1), bv_form='radioss',
                                                bulk_viscosity=(0.05, 1.1))
    for m in ('el', 'jc'):
        CASES['%scant_%s' % (tag, m)] = case_pcant(kind, m)
CASES['t10blk_jc_mean'] = case_pblk('tet10', 'jc', n=(1, 1, 1), volumetric='mean')
CASES['p6blk_jc_point'] = case_pblk('penta6', 'jc', n=(1, 1, 1), volumetric='point')
CASES['p6blk_jc_point_corot'] = case_pblk('penta6', 'jc', n=(1, 1, 1), volumetric='point',
                                          stress_update='corotational')
CASES['t10cant_jc_corot_mean'] = case_pcant('tet10', 'jc', stress_update='corotational', volumetric='mean')
# thermal J2 and FailureMaterial with ductile damage on the blocks that compile
THDUC = ('jcth', 'jcth_vp1', 'duc', 'duc_rate_exp', 'shear_energy', 'jcd_multi', 'duc_th', 'duc_nodel')
for m in THDUC:
    CASES['h1_%s' % m] = case_h1(m, vel=(3e3, 1.5e3, 1.2e4), T=6e-5)
    CASES['t1_%s' % m] = case_t1(m, vel=(3e3, 1.5e3, 1.2e4))
    CASES['ts1_%s' % m] = case_ts1(m, vel=(3e3, 1.5e3, 4e3))
    CASES['tblk_nodal_%s' % m] = case_pblk('tet4', m, vel=(3e3, 1.5e3, 1.2e4), pressure='nodal')
    CASES['t10blk_%s' % m] = case_pblk('tet10', m, n=(1, 1, 1), vel=(3e3, 1.5e3, 1.2e4))
    CASES['p6blk_%s' % m] = case_pblk('penta6', m, n=(1, 1, 1), vel=(3e3, 1.5e3, 1.2e4))
CASES['h1_duc_phys_tan'] = case_h1('duc', vel=(3e3, 1.5e3, 1.2e4), hourglass='physical', hg_plastic='tangent',
                                   time_step='current')
CASES['h1_duc_corot'] = case_h1('duc', vel=(3e3, 1.5e3, 1.2e4), stress_update='corotational')
for src in ('timestep', 'area', 'volume'):
    MATS['duc_%s' % src] = _charlen('duc', src)
    CASES['ts1_duc_N3_%s' % src] = case_ts1('duc_%s' % src, vel=(3e3, 1.5e3, 4e3), N=3)
MATS['duc_first'] = _charlen('duc', 'volume', current=False)     # length of the first increment
CASES['h1_duc_first'] = case_h1('duc_first', vel=(3e3, 1.5e3, 1.2e4))
CASES['ts1_duc_first'] = case_ts1('duc_first', vel=(3e3, 1.5e3, 4e3))
CASES['t10blk_duc_first'] = case_pblk('tet10', 'duc_first', n=(1, 1, 1), vel=(3e3, 1.5e3, 1.2e4))
MATS['duc_ts_N3'] = lambda: _with_points('duc_timestep', 3)()
CASES['ts1_duc_N3_npts3'] = case_ts1('duc_ts_N3', vel=(3e3, 1.5e3, 4e3), N=3)
CASES['t10blk_duc_npts4'] = case_pblk('tet10', None, n=(1, 1, 1), vel=(3e3, 1.5e3, 1.2e4), mk=_with_points('duc', 4))
CASES['p6blk_duc_npts6'] = case_pblk('penta6', None, n=(1, 1, 1), vel=(3e3, 1.5e3, 1.2e4), mk=_with_points('duc', 6))
CASES['cant_duc'] = case_cant('duc', v=4e4)
CASES['cant_jcth'] = case_cant('jcth', v=4e4)
CASES['tcant_duc'] = case_tcant('duc', v=4e4)
# Neo-Hooke and Mooney-Rivlin (large strain: top face at 0.1-0.4 mm/ms over 1.5 ms)
RUB = dict(vel=(100., 50., 300.), T=1.5e-3)
for m in ('nh', 'mr'):
    CASES['h1_%s' % m] = case_h1(m, v0=20., **RUB)
    CASES['t1_%s' % m] = case_t1(m, **RUB)
    CASES['tblk_nodal_%s' % m] = case_pblk('tet4', m, v0=20., pressure='nodal', **RUB)
    CASES['t10blk_%s' % m] = case_pblk('tet10', m, n=(1, 1, 1), v0=20., **RUB)
    CASES['p6blk_%s' % m] = case_pblk('penta6', m, n=(1, 1, 1), v0=20., **RUB)
CASES['h1_mr_corot'] = case_h1('mr', v0=20., stress_update='corotational', **RUB)
CASES['h1_nh_centre'] = case_h1('nh', v0=20., gradient='centre', length='radioss', **RUB)
CASES['h1_nh_phys'] = case_h1('nh', v0=20., hourglass='physical', **RUB)
CASES['h1_mr_stiff_corot'] = case_h1('mr', v0=20., hourglass='stiffness', stress_update='corotational', **RUB)
CASES['t1_mr_corot'] = case_t1('mr', stress_update='corotational', **RUB)
CASES['t10blk_nh_mean_corot'] = case_pblk('tet10', 'nh', n=(1, 1, 1), v0=20., volumetric='mean',
                                          stress_update='corotational', **RUB)
CASES['p6blk_mr_point'] = case_pblk('penta6', 'mr', n=(1, 1, 1), v0=20., volumetric='point', **RUB)
CASES['cant_nh'] = case_cant('nh', T=2e-3, v=500.)
CASES['tcant_mr'] = case_tcant('mr', T=2e-3, v=500.)
# bulk viscosity work with the mean of the start and end pressures (bv_energy = 'trapezoid')
TRZ = dict(bv_energy='trapezoid')
CASES['h1_jc_bvt'] = case_h1('jc', **TRZ)
CASES['h1_jc_abaqusbv_bvt'] = case_h1('jc', bv_form='abaqus', bulk_viscosity=(0.06, 1.2), **TRZ)
CASES['h1_jcero_bvt'] = case_h1('jcero', **TRZ)
CASES['cant_el_phys_bvt'] = case_cant('el', hourglass='physical', **TRZ)
CASES['ts1_jc_bvt'] = case_ts1('jc', **TRZ)
CASES['ts1_jcero_bvt'] = case_ts1('jcero', **TRZ)
CASES['ts1_jcero_all_bvt'] = case_ts1('jcero', N=3, erosion='all', length='fb', **TRZ)
CASES['t1_jc_bvt'] = case_t1('jc', **TRZ)
CASES['t1_jc_radioss_bvt'] = case_t1('jc', bv_form='radioss', bulk_viscosity=(0.05, 1.1), **TRZ)
CASES['tblk_nodal_jc_bvt'] = case_pblk('tet4', 'jc', pressure='nodal', **TRZ)
CASES['t10blk_jc_bvt'] = case_pblk('tet10', 'jc', n=(1, 1, 1), **TRZ)
CASES['t10blk_jc_radioss_bvt'] = case_pblk('tet10', 'jc', n=(1, 1, 1), bv_form='radioss',
                                           bulk_viscosity=(0.05, 1.1), **TRZ)
CASES['p6blk_jc_bvt'] = case_pblk('penta6', 'jc', n=(1, 1, 1), **TRZ)
CASES['p6blk_jcero_all_bvt'] = case_pblk('penta6', 'jcero', n=(1, 1, 1), erosion='all', **TRZ)
CASES['dcb_el'] = case_dcb()
CASES['dcb_jc_phys'] = case_dcb(mat='jc', hourglass='physical')
CASES['plate'] = case_plate()


def rel(a, b, floor=0.):
    r"""``max |a - b| / max(max |b|, floor)``; equal entries count as no difference"""
    a, b = torch.as_tensor(a).double().cpu(), torch.as_tensor(b).double().cpu()
    if b.numel() == 0:
        return 0.
    fin = torch.isfinite(b)
    s = max(float(b[fin].abs().max()) if bool(fin.any()) else 0., floor)
    diff = torch.where(a == b, torch.zeros_like(a), (a - b).abs())
    d = float(diff.max())
    return d / s if s > 0 else d


def _states(model):
    r"""End states of the blocks with their floors: {name: (tensor, floor)}"""
    st = {}
    for k, b in enumerate(model.blocks):
        if isinstance(b, (Hex8R, TShell8, _PointSolid)):
            Em = getattr(b.material, 'E', b.material.wave_modulus)      # foams have no E
            L = float(b.V0.max()) ** (1. / 3.)
            hgf = 1e-6 * Em * (L if getattr(b, 'hourglass', 'physical') == 'physical' else L * L)
            if isinstance(b, _PointSolid):
                b.hgs = torch.zeros(1, dtype=torch.float64)
            st['sig%d' % k] = (b.sig, 1e-6 * Em)
            st['sloc%d' % k] = (b.sig_loc, 1e-6 * Em)
            if isinstance(b, (TShell8, _PointSolid)):
                st['failed%d' % k] = (b.failed_pts.double(), 0.)
            if hasattr(b, 'edmd'):
                st['edmd%d' % k] = (b.edmd, float(b.eint.abs().max()))
            if hasattr(b, '_dp'):
                st['dp%d' % k] = (b._dp, float(b.sig.abs().max()))     # a shift of the stresses
            svf = b.sv.reshape(-1, b.sv.shape[-1]) if b.sv.numel() else b.sv.reshape(b.ne, 0)
            # FailureMaterial: the total strain against its largest component (as u against the
            # largest displacement) and the stored stress with the floor of the stresses
            # (components that stay zero by symmetry carry only round-off)
            fl_ = {}
            fm = b.material
            if hasattr(fm, 'i_eps') and getattr(fm, 'ns', 0) == 6:
                ie, isg = fm.i_eps, fm.i_sig
                es = float(svf[:, ie:ie + 6].abs().max())
                fl_.update({j: max(es, 1e-12) for j in range(ie, ie + 6)})
                if fm.softening:
                    fl_.update({j: 1e-6 * Em for j in range(isg, isg + 6)})
            for j in range(svf.shape[1]):
                f = 1e-9 if j == 0 else max(1e-6 * float(svf[:, j].abs().max()), 1e-9)
                st['sv%d_%d' % (k, j)] = (svf[:, j], max(f, fl_.get(j, 0.)))
            st['hgs%d' % k] = (b.hgs, hgf)
            for nm in ('eint', 'ehg', 'evd', 'V'):
                st['%s%d' % (nm, k)] = (getattr(b, nm), 0.)
            if getattr(b, 'bv_energy', 'end') == 'trapezoid':
                st['qold%d' % k] = (b._q_old, 1e-6 * Em)
            # plastic dissipation on the scale of the internal energy (in elastic elements it is the
            # round-off of a difference of nearly equal numbers, not zero)
            st['edis%d' % k] = (b.edis, float(b.eint.abs().max()))
            st['act%d' % k] = (b.active.double(), 0.)
        elif isinstance(b, Cohesive8):
            m = b.material
            st['delta%d' % k] = (b.delta, 1e-6 * m.d0n)
            st['trac%d' % k] = (b.trac, 1e-6 * m.TN)
            st['kappa%d' % k] = (b.kappa, 1e-6 * m.d0n)
            st['D%d' % k] = (b.D, 0.)
            st['failed%d' % k] = (b.failed.double(), 0.)
            st['act%d' % k] = (b.active.double(), 0.)
            st['ceint%d' % k] = (b.eint, 0.)
            st['ese%d' % k] = (b.ese, 0.)
            st['S%d' % k] = (b.S, 0.)
    return st


EKEYS = ('ALLIE', 'ALLHG', 'ALLKE', 'ALLWK', 'ALLVD', 'ALLDMD', 'ALLPD')


def _perturbed(build):
    r"""The torch model of ``build`` with the initial coordinates scaled by 1 + 1e-15"""
    def b2(fused):
        m = build(False)
        m.X0 = m.X0 * (1. + 1e-15)
        return m
    return b2


def run_pair(build, n, device='cpu', device_time=None, sens=False):
    r"""Run a case with the torch and the compiled blocks; return (differences, increments,
    times, deleted counts)"""
    out, tm = [], []
    for fused in (False, True):
        m = _perturbed(build)(False) if (sens and fused) else build(fused)
        s = CrashSolver(m, device=device, device_time=device_time)
        H = {k: [] for k in ('u', 'v', 'rf', 'E', 'dt')}
        k = 0
        t0 = time.time()
        while s.t < m.T * (1 - 1e-12) and k < n:
            s.step()
            k += 1
            H['u'].append(s.u.clone()); H['v'].append(s.v.clone()); H['rf'].append(s.rf.clone())
            H['E'].append(torch.tensor([float(s.E.get(kk, 0.)) for kk in EKEYS]))
            H['dt'].append(torch.tensor([float(s.dt)]))
        if device == 'cuda':
            torch.cuda.synchronize()
        tm.append(time.time() - t0)
        H = {kk: torch.stack([x.cpu() if torch.is_tensor(x) else x for x in v]) for kk, v in H.items()}
        dl = sum(int((~b.active).sum()) for b in m.blocks if hasattr(b, 'active'))
        out.append((H, _states(m), k, dl))
    (H0, S0, k0, d0), (H1, S1, k1, d1) = out
    vmax = float(H0['v'].abs().max())
    fl = dict(v=1e-6 * vmax)
    d = {kk: rel(H1[kk], H0[kk], fl.get(kk, 0.)) for kk in H0}
    # energies one by one (each against its own scale)
    ie = float(H0['E'][:, 0].abs().max())
    for j, kk in enumerate(EKEYS):
        d[kk] = rel(H1['E'][:, j], H0['E'][:, j], ie if kk in ('ALLPD', 'ALLDMD') else 0.)
    del d['E']
    for kk, (t, f) in S0.items():
        d[kk] = rel(S1[kk][0], t, f)
    d['steps'] = '%d/%d' % (k0, k1)
    d['deleted'] = '%d/%d' % (d0, d1)
    return d, k0, tm


class _Nodes:
    r"""Node arrays of a solver for direct calls of ``block.forces`` (fint from zero)"""

    def __init__(self, s, advance=False):
        self.X0, self.u, self.v, self.mass = s.X0, s.u.clone(), s.v.clone(), s.mass
        if advance:
            # the displacement of the next increment (the forces at s.u were already evaluated
            # in the last step: a deformation-gradient material would see no change of F while
            # the strain increment from the velocities is not zero)
            self.u = self.u + s.dt * self.v
        self.fint = torch.zeros_like(s.u)


def one_increment(build, n, every=50, device='cpu'):
    r"""Run the torch model of a case; every ``every`` increments, evaluate one increment of each
    block with the torch block and with a compiled copy bound to the same state (cloned), and
    compare the nodal forces and the states. Returns the largest relative differences."""
    import copy
    m = build(False)
    s = CrashSolver(m, device=device)
    worst = {}
    k = 0
    while s.t < m.T * (1 - 1e-12) and k < n:
        s.step()
        k += 1
        if k % every:
            continue
        for b in m.blocks:
            fc = {Hex8R: fused_solid.FusedHex8R, Hex8RAxes: fused_solid.FusedHex8RAxes,
                  Cohesive8: fused_solid.FusedCohesive8,
                  TShell8: fused_solid.FusedTShell8, Tet4: fused_solid.FusedTet4,
                  Tet10M: fused_solid.FusedTet10M, Penta6: fused_solid.FusedPenta6}[type(b)]
            fb = copy.copy(b)
            for nm, v in vars(b).items():
                if torch.is_tensor(v):
                    setattr(fb, nm, v.clone())
            fb.__class__ = fc
            fb._bind(s)
            tb = copy.copy(b)
            for nm, v in vars(b).items():
                if torch.is_tensor(v):
                    setattr(tb, nm, v.clone())
            pb = copy.copy(b)
            for nm, v in vars(b).items():
                if torch.is_tensor(v):
                    setattr(pb, nm, v.clone())
            adv = bool(getattr(b.material, 'uses_F', False))      # deformation-gradient materials
            n0, n1, n2 = _Nodes(s, adv), _Nodes(s, adv), _Nodes(s, adv)
            n2.v = n2.v * (1. + 1e-15)        # torch with the velocities perturbed by 1e-15
            if adv:
                # and (deformation-gradient materials) a uniform stretch of 1e-16, a round-off
                # change of F and J (the pressure K(J - 1) of a nearly incompressible material and
                # the tracked modulus are sensitive to it)
                n2.u = n2.u + 1e-16 * s.X0
            type(b).forces(tb, n0, s.dt)
            fb.forces(n1, s.dt)
            type(b).forces(pb, n2, s.dt)
            mt = CrashModel(X0=m.X0, blocks=[tb], T=1.)
            S0 = _states(mt)
            # forces against the largest element force (the nodal sums cancel)
            fsc = float(fb.fe.abs().max())
            for tag, blk, nd in (('', fb, n1), ('sens_', pb, n2)):
                S1 = _states(CrashModel(X0=m.X0, blocks=[blk], T=1.))
                scale = max(float(n0.fint.abs().max()), fsc)
                d = {tag + 'fint': rel(nd.fint, n0.fint, scale)}
                for kk, (t, f) in S0.items():
                    d[tag + kk] = rel(S1[kk][0], t, f)
                for kk, v in d.items():
                    worst[kk] = max(worst.get(kk, 0.), v)
    return worst, k


def timing(n_el=60, steps=200, device='cpu', mat='jc'):
    r"""Time per increment of the bonded-plate model: torch blocks, compiled blocks with the
    host-time solver and (CUDA) compiled blocks in the device-time mode; reproducible sums on"""
    from crashproof.explicit.determinism import set_deterministic
    set_deterministic(True)
    res = {}
    runs = [('torch', False, False), ('fused', True, False)]
    if device == 'cuda':
        runs.append(('fused_devtime', True, True))
    for name, fused, dtm in runs:
        m = plate_model(n=n_el, fused=fused, mat=mat, T=1.)
        s = CrashSolver(m, device=device, device_time=dtm)
        for _ in range(10):
            s.step()
        if device == 'cuda':
            torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(steps):
            s.step()
        if device == 'cuda':
            torch.cuda.synchronize()
        res[name] = (time.time() - t0) / steps
        res['ne'] = sum(b.ne for b in m.blocks)
        res['ALLIE_' + name] = float(s.E['ALLIE'])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('names', nargs='*')
    ap.add_argument('--n', type=int, default=400)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--timing', action='store_true')
    ap.add_argument('--n_el', type=int, default=60)
    ap.add_argument('--steps', type=int, default=200)
    ap.add_argument('--det', action='store_true', help='reproducible sums (set_deterministic)')
    ap.add_argument('--sens', action='store_true', help='torch against torch with X0 (1 + 1e-15)')
    ap.add_argument('--onestep', action='store_true', help='one increment from the same state')
    a = ap.parse_args()
    if a.det:
        from crashproof.explicit.determinism import set_deterministic
        set_deterministic(True)
    torch.set_default_dtype(torch.float64)
    if a.timing:
        r = timing(a.n_el, a.steps, a.device)
        print('timing %s: %d elements, %d threads' % (a.device, r['ne'], torch.get_num_threads()))
        for nm in ('torch', 'fused', 'fused_devtime'):
            if nm in r:
                print('  %-14s %.3e s/increment  speed-up %5.1f  ALLIE %.12e'
                      % (nm, r[nm], r['torch'] / r[nm], r['ALLIE_' + nm]), flush=True)
        return
    names = a.names or list(CASES)
    worst = 0.
    for nm in names:
        t0 = time.time()
        if a.onestep:
            dd, k = one_increment(CASES[nm], a.n, device=a.device)
            d = {kk: v for kk, v in dd.items() if not kk.startswith('sens_')}
            ds = {kk[5:]: v for kk, v in dd.items() if kk.startswith('sens_')}
            w, ws = max(d.values()), max(ds.values())
            worst = max(worst, w)
            top = sorted(d.items(), key=lambda kv: -kv[1])[:3]
            tops = sorted(ds.items(), key=lambda kv: -kv[1])[:2]
            print('%-28s one increment every 50 of %d: max %.2e  (%s)  torch/perturbed torch %.2e (%s)'
                  % (nm, k, w, ', '.join('%s %.1e' % kv for kv in top), ws, ', '.join('%s %.1e' % kv for kv in tops)),
                  flush=True)
            continue
        d, k, tm = run_pair(CASES[nm], a.n, a.device, sens=a.sens)
        num = {kk: v for kk, v in d.items() if not isinstance(v, str)}
        w = max(num.values())
        worst = max(worst, w)
        top = sorted(num.items(), key=lambda kv: -kv[1])[:3]
        print('%-28s steps %s deleted %-7s max %.2e  (%s)  torch %.2fs fused %.2fs'
              % (nm, d['steps'], d['deleted'], w, ', '.join('%s %.1e' % kv for kv in top), tm[0], tm[1]),
              flush=True)
    print('WORST %.3e' % worst)


if __name__ == '__main__':
    main()
