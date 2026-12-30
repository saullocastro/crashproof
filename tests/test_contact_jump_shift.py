"""Energy-conserving penetration jumps of TYPE25 (``penetration_jump='shift'``).

A small square shell (four free nodes of mass ``m``, no stiffness) lands with a slow normal
velocity on a fixed plate of two segments of different thickness and slides across the line
between them while in contact. The gap of the pair changes by the difference of the half
thicknesses at the line: the penetration jumps (thin to thick) or drops (thick to thin) without
normal motion. Without damping and friction, a conservative contact keeps the contact energy
``ALLCT`` (work of the contact forces) equal to the stored elastic energy at every increment
and gives back the initial kinetic energy once the square has left.
"""
import math
import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'tests'))

from crashproof.explicit.contact import Surface, Type25  # noqa: E402
from crashproof.explicit.fused_contact import fuse_contacts  # noqa: E402
from crashproof.explicit.model import CrashModel, Prescribed  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402
from test_fused_contact import Masses  # noqa: E402

T1, T2, TS = 0.1, 0.12, 0.1         # thin and thick plate segments, square
E, M, VZ, VX = 100., 1., 0.06, 0.5


def case_step(direction=1, law='shift', drop=0.):
    """Square of side 0.2 sliding along x (``direction`` +1: thin to thick, -1: thick to thin)
    while it bounces on the plate; returns (model, contact, increments)"""
    tA, tB = (T1, T2) if direction > 0 else (T2, T1)
    Xp = np.array([[-2., -1, 0], [0, -1, 0], [2, -1, 0], [-2, 1, 0], [0, 1, 0], [2, 1, 0]])
    segp = np.array([[0, 1, 4, 3], [1, 2, 5, 4]])
    thick = np.array([tA, tB])
    g0 = 0.5 * (tA + TS)                  # gap over the first segment
    k = 0.5 * E * tA
    om = math.sqrt(k / M)
    tc = math.pi / om                      # duration of the contact
    xc = -VX * 0.5 * tc                    # crosses x = 0 in the middle of the contact
    a = 0.1
    Xs = np.array([[xc - a, -a, g0], [xc + a, -a, g0], [xc + a, a, g0], [xc - a, a, g0]])
    if direction < 0:
        Xp[:, 0] *= -1
        segp = segp[:, [1, 0, 3, 2]]       # keep the normal +z
        Xs[:, 0] *= -1
    X = np.vstack([Xp, Xs])
    v = np.zeros_like(X)
    v[6:] = [direction * VX, 0., -VZ]
    dt = 0.005 / om
    ct = Type25(Surface(segp, thick=thick, kseg=E * thick), Surface(np.array([[6, 7, 8, 9]]), thick=TS, kseg=E * TS),
                vis_s=0., penetration_jump=law)
    model = CrashModel(X0=X, blocks=[Masses(M * np.ones(len(X)), dt / 0.9)], contacts=[ct], v0=v,
                       prescribed=[Prescribed(np.arange(6), (0, 1, 2))], T=1.6 * tc)
    return model, ct, 10 ** 6


def run(direction, law, fused=False):
    model, ct, _ = case_step(direction, law)
    if fused:
        assert fuse_contacts(model) == 1
    s = CrashSolver(model)
    ke = lambda: float(0.5 * (s.mass[:, None] * s.v ** 2).sum())
    ke0 = ke()
    err, emax, pmax, on = 0., 0., 0., False
    while s.t < model.T * (1 - 1e-12):
        s.step()
        h = ct.history()
        err = max(err, abs(h['energy'] - h['eelastic']))
        emax = max(emax, h['eelastic'])
        on = on or h['npairs'] > 0
    ke1 = ke()
    return dict(err=err, emax=emax, ke0=ke0, ke1=ke1, npairs=ct.npairs, on=on, energy=ct.energy)


@pytest.mark.parametrize('direction', [1, -1], ids=['jump', 'drop'])
def test_shift_conserves_energy(direction):
    r"""``'shift'`` conserves the energy when the gap jumps or drops between two segments

    At every increment the contact energy equals the stored elastic energy; after the contact the
    square has its initial kinetic energy. Tolerance 5e-3 of the largest elastic energy: at the
    switch of segment the closing displacement uses the mid-step velocity, an error of order
    `F v_n dt`."""
    r = run(direction, 'shift')
    assert r['on'] and r['emax'] > 0
    # ALLCT equals the stored elastic energy at every increment (trapezoid rule; at the switch of
    # segment an error of order F v_n dt: the closing displacement uses the mid-step velocity)
    assert r['err'] < 5e-3 * r['emax'], r
    # the square has left with its initial kinetic energy
    assert r['npairs'] == 0, r
    assert abs(r['energy']) < 5e-3 * r['emax'], r
    assert abs(r['ke1'] - r['ke0']) < 5e-3 * r['emax'], r


@pytest.mark.parametrize('direction', [1, -1], ids=['jump', 'drop'])
def test_stiffness_law_does_not(direction):
    r"""The default law creates energy at a jump of the gap and loses it at a drop

    Control of the test case of ``test_shift_conserves_energy``: the energy error exceeds 10 % and
    the change of kinetic energy 5 % of the largest elastic energy, with the expected sign."""
    # the default law creates energy at the jump and loses it at the drop: the test case sees it
    r = run(direction, True)
    assert r['err'] > 0.1 * r['emax'], r
    assert (r['ke1'] - r['ke0']) * direction > 0.05 * r['emax'], r


def test_default_unchanged():
    r"""``penetration_jump=True`` and ``'stiffness'`` are the same law, bit for bit

    Displacements and contact energy are compared at every increment; an unknown name raises
    ``ValueError``."""
    # penetration_jump=True and 'stiffness' are the same law (the default)
    for law in (True, 'stiffness'):
        model, ct, _ = case_step(1, law)
        model0, ct0, _ = case_step(1, True)
        assert not ct.jump_shift and ct.penetration_jump
        s, s0 = CrashSolver(model), CrashSolver(model0)
        while s0.t < model0.T * (1 - 1e-12):
            s.step()
            s0.step()
            assert torch.equal(s.u, s0.u) and ct.energy == ct0.energy
    with pytest.raises(ValueError):
        Type25(Surface(np.array([[0, 1, 2, 3]])), penetration_jump='other')


@pytest.mark.parametrize('direction', [1, -1], ids=['jump', 'drop'])
def test_shift_compiled_equals_torch(direction):
    r"""Compiled contact against the torch contact with the ``'shift'`` law

    Energy error, largest elastic energy, final kinetic energy and contact energy agree to 1e-12 of
    the largest elastic energy."""
    a, b = run(direction, 'shift'), run(direction, 'shift', fused=True)
    for key in ('err', 'emax', 'ke1', 'energy'):
        assert abs(a[key] - b[key]) <= 1e-12 * max(abs(a['emax']), 1e-300), (key, a, b)


def case_t_joint(law, noise=0., fused=False):
    """Plate 30 x 30 of thickness 2 and a separate web of thickness 1 that starts 0.6 above its mid-surface (gap 1.5), all
    moving with the same velocity; ``noise``: random part of the velocities"""
    def grid(n, h, o, e2, n0):
        i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1))
        X = np.asarray(o) + h * (i.reshape(-1, 1) * np.array([1., 0, 0]) + j.reshape(-1, 1) * np.asarray(e2))
        a = (np.arange(n)[None] + (n + 1) * np.arange(n)[:, None]).reshape(-1) + n0
        return X, np.stack([a, a + 1, a + n + 2, a + n + 1], 1)
    Xa, Sa = grid(6, 5., (0., 0., 0.), (0., 1., 0.), 0)
    Xb, Sb = grid(4, 4., (6., 14., 0.6), (0., 0., 1.), len(Xa))
    X = np.vstack([Xa, Xb])
    t = np.r_[np.full(len(Sa), 2.), np.ones(len(Sb))]
    ct = Type25(Surface(np.vstack([Sa, Sb]), thick=t, kseg=7e7 * t), penetration_jump=law)
    v = np.tile([0., 0., -9e3], (len(X), 1)) + noise * np.random.default_rng(0).standard_normal(X.shape)
    model = CrashModel(X0=X, blocks=[Masses(1e-5 * np.ones(len(X)), 1e-7)], contacts=[ct], v0=v, T=1.)
    if fused:
        assert fuse_contacts(model) == 1
    return CrashSolver(model), ct


@pytest.mark.parametrize('fused', [False, True], ids=['torch', 'compiled'])
@pytest.mark.parametrize('law', [True, 'shift'], ids=['stiffness', 'shift'])
def test_initial_penetration_gives_no_energy(law, fused):
    r"""Shells that start inside each other's thickness do not get energy from the contact

    Without relative motion there is no force at all. With a small random motion the contact energy stays below the kinetic
    energy of that motion. Before the repair the ``'shift'`` law took a pair without history at its full depth and gave out 1.2e8,
    the elastic energy of the initial penetration."""
    s, ct = case_t_joint(law, fused=fused)
    assert int((ct.passes[0].p0 > 0).sum()) >= 5
    for _ in range(50):
        s.step()
    assert abs(ct.energy) < 1e-6 and float(s.fcont.abs().max()) < 1e-3
    s, ct = case_t_joint(law, noise=1., fused=fused)
    ke = 0.5 * 1e-5 * 3 * len(s.X0)
    for _ in range(200):
        s.step()
        assert -ct.energy < ke


@pytest.mark.parametrize('crossing', ['normal', 'passage'])
@pytest.mark.parametrize('fused', [False, True], ids=['torch', 'compiled'])
def test_changing_pairs_create_no_energy(fused, crossing):
    r"""The ``'shift'`` law keeps the energy when the pairs change their segments, edges and normals

    Two crumpled sheets in contact with themselves and each other, nodes and edges, without friction and damping. For all pairs with history
    the change of the stored energy is the work of the forces to round-off
    (:class:`~crashproof.explicit.contact_audit.ContactAudit`); the default law creates more than 1 % of the stored energy there. The sum
    of the audit is the contact energy."""
    from crashproof.explicit.contact_audit import ContactAudit
    from test_fused_contact import case_sheets
    res = {}
    for law in ('shift', True):
        model, ct, n = case_sheets(fric=0., vis_s=0., penetration_jump=law, seed=8)
        ct.crossing = crossing
        if fused:
            assert fuse_contacts(model) == 1
        s, audit = CrashSolver(model), ContactAudit(ct)
        s.step()
        e0, top = ct.energy, 0.
        for _ in range(n):
            s.step()
            top = max(top, ct.eelastic)
        a = audit.summary()
        assert abs(sum(sum(q.values()) for q in a['given'].values()) + ct.energy - e0) < 1e-9 * top
        assert all(a['count'][k]['other segment'] > 0 and a['count'][k]['steady'] > 1000 for k in ('ns', 'ee')), a['count']
        res[law] = max(abs(a['created'][k][q]) for k in ('ns', 'ee') for q in ('steady', 'other segment', 'jump', 'stiffer', 'softer')) / top
    assert res['shift'] < 1e-9 and res[True] > 1e-2, res
