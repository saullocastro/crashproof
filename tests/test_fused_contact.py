"""Compiled TYPE25 contact (:mod:`crashproof.explicit.fused_contact`) against the torch interface.

Every case runs twice, with :class:`~crashproof.explicit.contact.Type25` and with
:class:`~crashproof.explicit.fused_contact.FusedType25` (CPU extension, built on first use, about
20 s, cached in ``$FEX_BUILD_DIR/contact_cpu``), and compares after every increment: the
displacements and contact forces, the energies (``energy``, ``efric``, ``wfric``, ``edamp``,
``eelastic`` and the edge-to-edge parts), the resultants and impulses, the contact time step,
the nodal stiffness, the number of pairs and, per pass, the selected pairs and the history of
every secondary entity (friction force, side, segment, initial penetration, previous
penetration and stiffness). The cases are those of ``tests/test_contact.py`` for TYPE25 (drop
on a plate, self-contact of separate bodies starting close, block sliding with friction on a
solid face, oblique impact, folding strip, edge-to-edge crossing plates) and two crumpled
sheets that switch on the remaining options (edge-to-edge ``iedge`` 22 in self-contact,
friction laws and filters, ``istf`` variants, ``inacti`` 5, ``ishape`` 2, triangles, element
deletion with ``idel``, activation window).
"""
import math
import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from crashproof.explicit.contact import Surface, Type25  # noqa: E402
from crashproof.explicit.fused_contact import FusedType25, fuse_contacts  # noqa: E402
from crashproof.explicit.model import CrashModel, Load, Prescribed  # noqa: E402
from crashproof.explicit.rigid import RigidBody  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402

DT = torch.float64
TOL = 1e-12


class Masses:
    """Lumped masses without stiffness (test block); ``kill``: {increment: elements} switched
    off (``active``) at that increment, for the deletion switches of the interfaces"""

    def __init__(self, m, dt_elem, ne=1, kill=None):
        self.m = np.asarray(m, float)
        self.dt_elem = dt_elem
        self.ne = ne
        self.kill = kill or {}
        self.inc = 0

    def setup(self, s):
        self.dev = s.dev
        self.eint = torch.zeros(1, dtype=DT, device=s.dev)
        self.active = torch.ones(self.ne, dtype=torch.bool, device=s.dev)

    def masses(self, scale):
        m = torch.as_tensor(self.m, dtype=DT, device=self.dev)
        return m, torch.zeros_like(m)

    def stable_dt(self):
        return torch.full((1,), self.dt_elem, dtype=DT, device=self.dev)

    def forces(self, s, dt):
        self.inc += 1
        if self.inc in self.kill:
            self.active[torch.as_tensor(self.kill[self.inc], device=self.dev)] = False


class Truss:
    """Springs ``f = k (L - L0)`` along the current axis (test block)"""

    def __init__(self, conn, k, dt_elem):
        self.conn = np.asarray(conn)
        self.k = k
        self.dt_elem = dt_elem

    def setup(self, s):
        self.dev = s.dev
        self.c = torch.as_tensor(self.conn, device=s.dev)
        self.L0 = (s.X0[self.c[:, 1]] - s.X0[self.c[:, 0]]).norm(dim=-1)
        self.eint = torch.zeros(len(self.conn), dtype=DT, device=s.dev)
        self.nn = s.nn

    def masses(self, scale):
        z = torch.zeros(self.nn, dtype=DT, device=self.dev)
        return z, z.clone()

    def stable_dt(self):
        return torch.full((len(self.conn),), self.dt_elem, dtype=DT, device=self.dev)

    def forces(self, s, dt):
        x = s.X0 + s.u
        d = x[self.c[:, 1]] - x[self.c[:, 0]]
        L = d.norm(dim=-1)
        f = (self.k * (L - self.L0) / L)[:, None] * d
        s.fint.index_add_(0, self.c[:, 1], f)
        s.fint.index_add_(0, self.c[:, 0], -f)
        self.eint = 0.5 * self.k * (L - self.L0) ** 2


def _plate(off, L=10.):
    return np.array([[-L, -L, 0.], [L, -L, 0.], [L, L, 0.], [-L, L, 0.]]), np.array([[0, 1, 2, 3]]) + off


def _square(c, a=0.2, z=0.):
    return np.array([[c[0] - a, c[1] - a, z], [c[0] + a, c[1] - a, z], [c[0] + a, c[1] + a, z],
                     [c[0] - a, c[1] + a, z]])


# ------------------------------------------------------------------------------------------------
# cases: functions returning (model, contact, increments)
# ------------------------------------------------------------------------------------------------
def case_drop(vis_s=0.):
    m, v0, E, t1, t2 = 0.5, 2.0, 1e5, 0.2, 0.1
    Xp, segp = _plate(0)
    gap = 0.5 * (t1 + t2)
    X = np.vstack([Xp, _square((0.05, -0.03), z=gap + 0.05)])
    om = math.sqrt(0.5 * E * t1 / m)
    dt = 0.01 / om
    ct = Type25(Surface(segp, thick=t1, kseg=E * t1), Surface(np.array([[4, 5, 6, 7]]), thick=t2, kseg=E * t2),
                vis_s=vis_s)
    v = np.zeros((8, 3))
    v[4:, 2] = -v0
    v[4:, 0] = 0.1
    model = CrashModel(X0=X, blocks=[Masses(np.r_[np.ones(4), m * np.ones(4)], dt / 0.9)], contacts=[ct], v0=v,
                       prescribed=[Prescribed(np.arange(4), (0, 1, 2))], T=1.)
    return model, ct, 400


def case_self_close():
    m, v0, E, t1, t2 = 0.5, 2.0, 1e5, 0.2, 0.1
    Xp, segp = _plate(0)
    gap = 0.5 * (t1 + t2)
    X = np.vstack([Xp, _square((0., 0.), z=gap + 0.05)])
    om = math.sqrt(0.5 * E * t1 / m)
    dt = 0.01 / om
    surf = Surface(np.vstack([segp, [[4, 5, 6, 7]]]), thick=[t1, t2], kseg=[E * t1, E * t2])
    ct = Type25(surf, vis_s=0.)
    v = np.zeros((8, 3))
    v[4:, 2] = -v0
    model = CrashModel(X0=X, blocks=[Masses(np.r_[np.ones(4), m * np.ones(4)], dt / 0.9)], contacts=[ct], v0=v,
                       prescribed=[Prescribed(np.arange(4), (0, 1, 2))], T=1.)
    return model, ct, 400


def case_sliding():
    m, mu, g, v0, E, t1 = 1.0, 0.3, 50., 1.0, 1e7, 0.1
    Xp, segp = _plate(0)
    k0 = 0.5 * E * t1
    gap = 0.5 * t1
    X = np.vstack([Xp, _square((0., 0.), z=gap - m * g / k0)])
    om = math.sqrt(k0 / m)
    dt = 0.05 / om
    ct = Type25(Surface(segp, thick=t1, kseg=E * t1), Surface(np.array([[4, 5, 6, 7]]), thick=0., kseg=E * t1),
                fric=mu)
    v = np.zeros((8, 3))
    v[4:, 0] = v0
    model = CrashModel(X0=X, blocks=[Masses(np.r_[np.ones(4), m * np.ones(4)], dt / 0.9)], contacts=[ct], v0=v,
                       prescribed=[Prescribed(np.arange(4), (0, 1, 2))], loads=[Load(np.arange(4, 8), 2, -m * g)],
                       T=1.)
    return model, ct, 600


def case_oblique():
    m, E, t1, k_spr = 0.3, 2e5, 0.1, 5e4
    Xp, segp = _plate(0)
    th = math.radians(20.)
    sq = _square((0., 0.), a=0.3, z=0.)
    R = np.array([[math.cos(th), 0, math.sin(th)], [0, 1, 0], [-math.sin(th), 0, math.cos(th)]])
    sq = sq @ R.T
    sq[:, 2] += 0.4 - sq[:, 2].min()
    X = np.vstack([Xp, sq])
    conn = np.array([[4, 5], [5, 6], [6, 7], [7, 4], [4, 6], [5, 7]])
    om = math.sqrt(max(k_spr * 4, 0.5 * E * t1) / m)
    dt = 0.04 / om
    ct = Type25(Surface(segp, thick=t1, kseg=E * t1), Surface(np.array([[4, 5, 6, 7]]), thick=t1, kseg=E * t1),
                vis_s=0.)
    v = np.zeros((8, 3))
    v[4:] = [1.0, 0.3, -2.0]
    model = CrashModel(X0=X, blocks=[Masses(np.r_[np.ones(4), m * np.ones(4)], dt / 0.9),
                                     Truss(conn, k_spr, dt / 0.9)],
                       contacts=[ct], v0=v, prescribed=[Prescribed(np.arange(4), (0, 1, 2))], T=0.45)
    return model, ct, 10 ** 6


def case_fold(penetration_jump=True):
    nx, L, w, t, m = 6, 1.2, 0.4, 0.04, 0.05
    xs = np.linspace(-L, L, 2 * nx + 1)
    X = np.array([[x, y, 0.] for x in xs for y in (0., w)])
    nid = lambda i, j: 2 * i + j
    segs = np.array([[nid(i, 0), nid(i + 1, 0), nid(i + 1, 1), nid(i, 1)] for i in range(2 * nx)])
    flap = np.array([n for n in range(len(X)) if X[n, 0] > 1e-12])
    fixed = np.array([n for n in range(len(X)) if X[n, 0] <= 1e-12])
    conn = []
    for i in range(nx, 2 * nx):
        a, b, c, d = segs[i]
        conn += [[a, b], [b, c], [c, d], [d, a], [a, c], [b, d]]
    conn = np.unique(np.sort(np.array(conn), 1), axis=0)
    k_spr, E = 2e4, 1e6
    dt = 0.05 / math.sqrt(4 * k_spr / m)
    omega = 6.
    v = np.zeros_like(X)
    v[flap] = omega * np.cross(np.array([0., -1., 0.]), X[flap])
    ct = Type25(Surface(segs, thick=t, kseg=E * t), vis_s=0., penetration_jump=penetration_jump)
    model = CrashModel(X0=X, blocks=[Masses(m * np.ones(len(X)), dt / 0.9), Truss(conn, k_spr, dt / 0.9)],
                       contacts=[ct], v0=v, prescribed=[Prescribed(fixed, (0, 1, 2))], T=1.25 * math.pi / omega)
    return model, ct, 10 ** 6


def case_edges():
    E, t, h, v0, Mn = 1e5, 0.1, 0.3, 1.0, 0.25
    A = np.array([[-1., 0, -1], [1, 0, -1], [1, 0, 0], [-1, 0, 0]])
    B = np.array([[0., -1, h], [0, 1, h], [0, 1, h + 1], [0, -1, h + 1]])
    X = np.vstack([A, B, [[0.1, 0., h + 0.5]]])
    ct = Type25(Surface(np.array([[0, 1, 2, 3]]), thick=t, kseg=E * t),
                Surface(np.array([[4, 5, 6, 7]]), thick=t, kseg=E * t), iedge=1, vis_s=0., fric=0.2)
    om = math.sqrt(0.5 * E * t / (4 * Mn))
    dt = 0.01 / om
    v = np.zeros((9, 3))
    v[4:, 2] = -v0
    v[4:, 0] = 0.05
    rb = RigidBody(8, [4, 5, 6, 7], ispher=1)
    model = CrashModel(X0=X, blocks=[Masses(np.r_[np.ones(4), Mn * np.ones(4), 0.], dt / 0.9)], rigid=[rb],
                       contacts=[ct], v0=v, prescribed=[Prescribed(np.arange(4), (0, 1, 2))],
                       T=(h - 0.5 * t) / v0 + 1.5 * math.pi / om)
    return model, ct, 10 ** 6


def _sheets(seed=0, n1=6, n2=5, tri=True):
    """Two sheets (bottom n1 x n1 quads at z = 0, fixed border; top n2 x n2 quads, some split into
    triangles, tilted, starting inside the gap of the bottom one) as one self-contact surface"""
    rng = np.random.default_rng(seed)
    L1, L2 = 1.0, 0.7
    g1 = np.linspace(-L1, L1, n1 + 1)
    X1 = np.array([[x, y, 0.] for x in g1 for y in g1])
    id1 = lambda i, j: i * (n1 + 1) + j
    S1 = [[id1(i, j), id1(i + 1, j), id1(i + 1, j + 1), id1(i, j + 1)] for i in range(n1) for j in range(n1)]
    g2 = np.linspace(-L2, L2, n2 + 1)
    off = len(X1)
    X2 = np.array([[x + 0.03, y - 0.02, 0.035 + 0.03 * x + 0.02 * y] for x in g2 for y in g2])
    X2 += 0.004 * rng.standard_normal(X2.shape)
    id2 = lambda i, j: off + i * (n2 + 1) + j
    S2 = []
    for i in range(n2):
        for j in range(n2):
            a, b, c, d = id2(i, j), id2(i + 1, j), id2(i + 1, j + 1), id2(i, j + 1)
            if tri and (i + j) % 3 == 0:
                S2 += [[a, b, c, c], [a, c, d, d]]
            else:
                S2.append([a, b, c, d])
    X = np.vstack([X1, X2])
    segs = np.array(S1 + S2)
    conn = []
    for s in S2:
        q = list(dict.fromkeys(s))
        conn += [[q[k], q[(k + 1) % len(q)]] for k in range(len(q))]
        if len(q) == 4:
            conn += [[q[0], q[2]], [q[1], q[3]]]
    conn = np.unique(np.sort(np.array(conn), 1), axis=0)
    border = np.array([id1(i, j) for i in range(n1 + 1) for j in range(n1 + 1)
                       if i in (0, n1) or j in (0, n1)])
    thick = np.r_[np.full(len(S1), 0.04), np.full(len(S2), 0.03)]
    v = np.zeros_like(X)
    v[off:] = [0.4, -0.2, -1.5] + 0.3 * rng.standard_normal((len(X2), 3))
    v[:off, 2] = 0.2 * rng.standard_normal(off)
    v[border] = 0.
    return X, segs, conn, border, thick, v, len(S1)


def case_sheets(fric=0.25, ifric=0, ifiltr=0, istf=1000, inacti=1000, ishape=1, iedge=22, vis_s=None, stfac=1.3,
                tstart=0., tstop=0., idel=0, seed=0, penetration_jump=True, gap_max=0., crossing='normal', speed=1.):
    X, segs, conn, border, thick, v, ns1 = _sheets(seed)
    E, m, k_spr = 1e5, 0.02, 3e3
    dt = 0.05 / math.sqrt(4 * k_spr / m)
    blk = Masses(m * np.ones(len(X)), dt / 0.9, ne=len(segs),
                 kill={60: np.arange(ns1, len(segs), 3), 120: np.arange(0, ns1, 4)} if idel else None)
    elements = [(blk, np.arange(len(segs)), np.arange(len(segs)))] if idel else None
    surf = Surface(segs, thick=thick, kseg=E * thick, elements=elements)
    C = (0.01, 0.002, 1e-4, 1e-5, 1e-3) if ifric == 1 else ((0.1, 0.5) if ifric == 4 else ())
    ct = Type25(surf, fric=fric, ifric=ifric, C=C, ifiltr=ifiltr, xfreq=0.6 if ifiltr == 1 else 20.,
                istf=istf, stfac=stfac, stmin=1., stmax=1e9, stfac_mdt=0.2, inacti=inacti, ishape=ishape,
                iedge=iedge, vis_s=vis_s, tstart=tstart, tstop=tstop, idel=idel, rebuild_every=7,
                penetration_jump=penetration_jump, gap_max_s=gap_max, crossing=crossing)
    model = CrashModel(X0=X, blocks=[blk, Truss(conn, k_spr, dt / 0.9)], contacts=[ct], v0=speed * v,
                       prescribed=[Prescribed(border, (0, 1, 2))], T=1.)
    return model, ct, 250


CASES = {
    'drop': case_drop,
    'drop_damped': lambda: case_drop(vis_s=None),
    'self_close': case_self_close,
    'sliding': case_sliding,
    'oblique': case_oblique,
    'fold': case_fold,
    'edges': case_edges,
    'sheets': case_sheets,
    # ifric 1 without edge-to-edge: the edge pass has no area (pressure fn / 1e-30 in torch)
    'sheets_ifric1_filter1_istf2': lambda: case_sheets(ifric=1, ifiltr=1, istf=2, iedge=1000, seed=1),
    'sheets_ifric4_filter3_istf5_inacti5': lambda: case_sheets(ifric=4, ifiltr=3, istf=5, inacti=5, seed=2),
    'sheets_istf7_ishape2_nojump': lambda: case_sheets(istf=7, ishape=2, penetration_jump=False, seed=3),
    'sheets_istf3_frictionless_iedge13': lambda: case_sheets(fric=0., istf=3, iedge=13, vis_s=0.1, seed=4),
    'sheets_idel_window': lambda: case_sheets(idel=2, tstart=0.002, tstop=0.02, istf=4, seed=5),
    # energy-conserving jump law (penetration_jump='shift')
    # seed 8: seed 6 meets an exact distance tie of two segments sharing the closest edge, broken
    # differently by the torch and compiled round-off (same force)
    'sheets_shift': lambda: case_sheets(penetration_jump='shift', seed=8),
    'sheets_shift_inacti5_idel': lambda: case_sheets(penetration_jump='shift', inacti=5, idel=2, istf=2,
                                                     fric=0., seed=7),
    'fold_shift': lambda: case_fold(penetration_jump='shift'),
    # the laws of the general contact of Abaqus decks; fast enough that nodes pass mid-surfaces
    'sheets_shift_passage': lambda: case_sheets(penetration_jump='shift', crossing='passage', fric=0., stfac=0.3, speed=2., seed=8),
    'sheets_passage': lambda: case_sheets(crossing='passage', stfac=0.3, speed=2., seed=9),
}


# ------------------------------------------------------------------------------------------------
# comparison
# ------------------------------------------------------------------------------------------------
def _rel(a, b):
    a, b = torch.as_tensor(a, dtype=DT).double(), torch.as_tensor(b, dtype=DT).double()
    s = float(b.abs().max()) if b.numel() else 0.
    d = float((a - b).abs().max()) if b.numel() else 0.
    return d / s if s > 0 else d


def run_pair(name, nmax=None, direct=False, device='cpu', kinds=(False, True), cases=None):
    """Run case ``name`` with the torch and the compiled interface (``kinds``: compiled or not,
    run 0 is the reference) on ``device``; returns the largest relative differences (dict), the
    number of increments with contact and the number of increments. ``cases``: instead of ``CASES``"""
    out = []
    for fused in kinds:
        model, ct, n = (cases or CASES)[name]()
        if fused:
            if direct:
                ct.__class__ = FusedType25
            else:
                assert fuse_contacts(model) == 1
        s = CrashSolver(model, device=device)
        out.append((model, ct, s))
    (_, ct0, s0), (_, ct1, s1) = out
    n = min(n, nmax or n)
    diff, scale, on = {}, {}, 0

    def acc(key, a, b, abs_scale=None):
        a, b = torch.as_tensor(a, dtype=DT), torch.as_tensor(b, dtype=DT)
        sc = max(float(b.abs().max()) if b.numel() else 0., abs_scale or 0.)
        scale[key] = max(scale.get(key, 0.), sc)
        diff[key] = max(diff.get(key, 0.), float((a - b).abs().max()) if b.numel() else 0.)

    k = 0
    while s0.t < s0.model.T * (1 - 1e-12) and k < n:
        s0.step()
        s1.step()
        k += 1
        on += ct0.npairs > 0
        assert ct1.npairs == ct0.npairs, (name, k, ct1.npairs, ct0.npairs)
        acc('u', s1.u, s0.u)
        acc('v', s1.v, s0.v)
        acc('fcont', s1.fcont, s0.fcont)
        acc('stifn', ct1.nodal_stiffness(), ct0.nodal_stiffness())
        h0, h1 = ct0.history(), ct1.history()
        for key in ('energy', 'efric', 'wfric', 'edamp', 'eelastic', 'dt_contact'):
            acc(key, h1[key], h0[key])
        for key in ('fn', 'ft', 'imp_n', 'imp_t'):      # resultants as vectors
            acc(key, [h1[key + c] for c in 'xyz'], [h0[key + c] for c in 'xyz'])
        for key in ('wfric_ee', 'edamp_ee', 'eelastic_ee'):
            acc(key, getattr(ct1, key), getattr(ct0, key))
        acc('dt', s1.dt, s0.dt)
        for ip, (p0, p1) in enumerate(zip(ct0.passes, ct1.passes)):
            for key in ('ft', 'side', 'p0', 'pold', 'kold', 'pshift', 'last'):
                acc('%s%d' % (key, ip), getattr(p1, key), getattr(p0, key))
            if str(device) == 'cpu':
                assert torch.equal(p1.hseg, p0.hseg), (name, k, ip)
            else:
                # on a GPU an exact distance tie between two segments sharing the closest edge
                # can be broken differently (FMA rounding): count, forces are compared above
                diff['hseg_flips'] = diff.get('hseg_flips', 0.) + float((p1.hseg != p0.hseg).sum())
                scale['hseg_flips'] = 0.
    d = {key: diff[key] / scale[key] if scale[key] > 0 else diff[key] for key in diff}
    flips = d.pop('hseg_flips', 0.)
    if flips:
        print('%s: %d secondary-node increments with a different (tied) segment' % (name, flips))
    return d, on, k


@pytest.mark.parametrize('name', sorted(CASES))
def test_fused_type25_equals_torch(name):
    r"""The compiled Type25 equals the torch Type25 after every increment of each case of ``CASES``.

    The number of pairs and the selected segments are equal; displacements, forces, energies, time
    steps, stiffnesses and the history of the secondary entities agree to 1e-12 relative
    (round-off). Every case has contact."""
    d, on, k = run_pair(name)
    assert on > 0, name
    bad = {key: val for key, val in d.items() if not val < TOL}
    assert not bad, (name, bad)


def test_direct_class_and_candidates_tighter():
    r"""A Type25 switched to ``FusedType25`` before the set-up equals the torch one, with fewer
    candidates.

    All compared quantities agree to 1e-12 relative over 80 increments. After 40 increments the
    candidate pairs of each compiled pass are a proper subset of the torch ones."""
    # a FusedType25 switched before setup behaves the same; its candidate list is a subset of
    # the torch one (tighter distance filter)
    d, on, _ = run_pair('sheets', nmax=80, direct=True)
    assert on > 0 and max(d.values()) < TOL
    model, ct, _ = case_sheets()
    model2, ct2, _ = case_sheets()
    fuse_contacts(model2)
    s, s2 = CrashSolver(model), CrashSolver(model2)
    for _ in range(40):
        s.step()
        s2.step()
    for p, p2 in zip(ct.passes, ct2.passes):
        a = set(zip(p.cand[0].tolist(), p.cand[1].tolist()))
        b = set(zip(p2.cand[0].tolist(), p2.cand[1].tolist()))
        assert b <= a and len(b) < len(a)


def test_fuse_contacts_skips_subclasses():
    r"""``fuse_contacts`` compiles only the types themselves: a subclass of ``Type25`` and a ``Type11`` keep
    their class, with the reason in the report.

    With ``strict`` the subclass raises a ``NotImplementedError``."""
    from crashproof.explicit.contact_extra import Lines, Type11, Type24

    class Mine(Type25):
        pass
    model, ct, _ = case_drop()
    s = Surface(np.array([[0, 1, 2, 3]]), thick=0.1, kseg=1.)
    model.contacts += [Type24(s), Mine(s), Type11(Lines(np.array([[0, 1]]), size=0.1, kline=1.))]
    report = []
    assert fuse_contacts(model, report=report) == 2
    assert [type(c).__name__ for c in model.contacts] == ['FusedType25', 'FusedType24', 'Mine', 'Type11']
    assert len(report) == 2 and 'Mine' in report[0] and 'Type11' in report[1]
    assert fuse_contacts(model) == 0
    with pytest.raises(NotImplementedError, match='Mine'):
        fuse_contacts(model, strict=True)


# the TYPE25 tests of tests/test_contact.py (closed forms, invariances) with the compiled interface
_T25_TESTS = [('test_drop_on_plate_rebound', 'type25'), ('test_type25_self_contact_separate_bodies_start_close', None),
              ('test_block_sliding_with_friction', 'type25'), ('test_frictionless_oblique_impact_energy', None),
              ('test_rigid_motion_invariance_and_balance', 'type25'), ('test_folding_strip_self_contact', 'type25'),
              ('test_edge_to_edge_crossing_plates', None)]


@pytest.mark.parametrize('name,kind', _T25_TESTS)
def test_contact_tests_with_fused(name, kind, monkeypatch):
    r"""The Type25 tests of ``tests/test_contact.py`` pass with ``FusedType25`` in place of
    ``Type25``.

    References and tolerances are those of the original tests (closed forms, invariances, energy).
    """
    sys.path.insert(0, os.path.join(ROOT, 'tests'))
    import test_contact
    monkeypatch.setattr(test_contact, 'Type25', FusedType25)
    f = getattr(test_contact, name)
    f(kind) if kind else f()


# ------------------------------------------------------------------------------------- nodal arrays
_NODAL = ('stifn', 'f_prev', 'u_prev')


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='no CUDA device'))])
def test_nodal_arrays_updated_in_place(device, tmp_path):
    r"""``stifn``, ``f_prev`` and ``u_prev`` keep their memory over the increments, outside the active
    time of the interface and after a restart, and are not shared with the solver"""
    from crashproof.explicit.restart import load_restart, save_restart

    def make():
        model, ct, _ = case_drop()
        fuse_contacts(model)
        return CrashSolver(model, device=device), ct
    s, ct = make()
    ptr = {k: getattr(ct, k).data_ptr() for k in _NODAL}
    assert len(set(ptr.values())) == 3 and s.u.data_ptr() not in ptr.values()
    on = 0
    for _ in range(400):                        # the contact closes after about 350 increments
        s.step()
        on += ct.npairs > 0
        assert torch.equal(ct.u_prev, s.u) and torch.equal(ct.f_prev, s.fcont)
    assert on > 0 and ct.stifn.any() and ct.f_prev.any()
    assert {k: getattr(ct, k).data_ptr() for k in _NODAL} == ptr
    save_restart(s, str(tmp_path / 'r.rst'))
    s2, ct2 = make()
    load_restart(s2, str(tmp_path / 'r.rst'))
    ptr2 = {k: getattr(ct2, k).data_ptr() for k in _NODAL}
    assert all(torch.equal(getattr(ct2, k), getattr(ct, k)) for k in _NODAL)
    assert len(set(ptr2.values())) == 3 and s2.u.data_ptr() not in ptr2.values()
    ct2.tstop = 0.                              # switched off: zero force and stiffness, same memory
    s2.step()
    assert not ct2.stifn.any() and not ct2.f_prev.any()
    assert {k: getattr(ct2, k).data_ptr() for k in _NODAL} == ptr2


@pytest.mark.skipif(not torch.cuda.is_available(), reason='no CUDA device')
def test_nodal_arrays_not_rebound_in_graphs():
    r"""The CUDA graphs have no nodal array of the interface to copy back"""
    import test_fused_tied as tft
    m = tft._fuse_all(tft.tied_model('type25')[0])
    s = CrashSolver(m, device='cuda', device_time=True, cuda_graph=True)
    for _ in range(50):
        s.step()
    g, ct = s._graph, m.contacts[0]
    assert g.replays > 0 and g.captures >= 1
    rebound = {key for ph in g.changed.values() for key in ph}
    assert not rebound & {(id(ct), k) for k in _NODAL}
