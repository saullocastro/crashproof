r"""Contact stiffness that follows the increment, and the pin of ties without rotations, against numbers of Abaqus/Explicit 2021 (``verif/crash/contact_force``)"""
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'verif', 'crash', 'contact_force'))
import scenes  # noqa: E402

from crashproof.explicit.increment_penalty import IncrementPenalty, capacity  # noqa: E402


def test_capacity_is_the_observed_curve():
    r"""Twelve moduli over three decades; `\omega^2 = 4E/(\rho a^2)` of a square with `\nu = 0`"""
    w2 = 4. * torch.tensor(scenes.MODULI, dtype=torch.float64) * scenes.E0 / (scenes.RHO * 100.)
    k = capacity(torch.ones(12, dtype=torch.float64), w2, 8.393e-7) * 8.393e-7 ** 2
    np.testing.assert_allclose(k, scenes.OBSERVED, rtol=2e-3)


def test_plates_from_a_deck(tmp_path):
    r"""The same through reader, torch and compiled contact"""
    a, b = scenes.stiffness(tmp_path, compiled=False), scenes.stiffness(tmp_path)
    np.testing.assert_allclose(a, scenes.OBSERVED, rtol=2e-3)
    np.testing.assert_allclose(b, a, rtol=1e-12)


def test_sharing_keeps_the_stored_energy():
    r"""Two pairs at one main node: half of the stiffness each, the same energy"""
    class P:
        pass
    p, f = P(), dict(dtype=torch.float64)
    p.sec, p.main = torch.tensor([0, 1]), torch.tensor([[2, 2, 2, 2]])
    p.ks, p.km = torch.full((2,), 1., **f), torch.full((1,), 1., **f)
    p.pold, p.kold, p.hseg = torch.tensor([.1, .2], **f), torch.ones(2, **f), torch.tensor([0, 0])
    p.last = torch.zeros(2, 9, **f)
    p.last[:, 5:] = 0.25
    q = object.__new__(IncrementPenalty)
    q.cap, q.factor = torch.ones(3, **f), 1.
    e = 0.5 * p.kold * p.pold ** 2
    q.share([p])
    np.testing.assert_allclose(p.kold, 0.5)
    np.testing.assert_allclose(0.5 * p.kold * p.pold ** 2, e)


def test_pin_at_the_face_of_the_main_shell(tmp_path):
    r"""A clip that folds beside its tie: within 3 % of Abaqus with the pin at the face, 30 % off with the pin at the secondary node"""
    a, u, err = scenes.clips(tmp_path, compiled=False)
    b, v, _ = scenes.clips(tmp_path)
    for n, x in scenes.CLIPS.items():
        assert a[n] == pytest.approx(x, rel=0.03), n
    assert abs(err) < 2e-3
    np.testing.assert_allclose(v, u, atol=1e-9 * abs(u).max())
    old = scenes.clips(tmp_path, faces=False)[0]
    assert old['C'] < 0.7 * scenes.CLIPS['C'] and old['O'] > 1.3 * scenes.CLIPS['O']
