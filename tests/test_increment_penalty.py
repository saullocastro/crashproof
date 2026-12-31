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
    q = IncrementPenalty()
    q.cap = torch.ones(3, **f)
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


@pytest.mark.parametrize('case', ['increment', 'damped', 'istf7'])
def test_a_design_in_a_batch_has_the_stiffness_of_its_own_run(case):
    r"""Two designs whose increments differ and change (nodal time step), against runs of their own with the increments of the batch. These kept the increment of the
    set-up for the stiffness: 4e-4 (``increment``) and 2e-2 (``istf7``) of the largest displacement. ``damped``: `\Delta t` of the design is that after its damping"""
    from crashproof.explicit.batch_models import BatchSolver
    from crashproof.explicit.solver import CrashSolver
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'verif', 'crash', 'matrix'))
    import matrix
    import models
    import ways
    row = {**matrix.BASE, 'shell': 'shell4', 'joint': 'cohesive-contact', 'contact': 'increment', 'dt': 'nodal', 'hook': 'rayleigh' if case == 'damped' else None}

    def new(**kw):
        m = ways.new(row, 'compiled', end=0.6 * models.T, **kw)
        if case == 'istf7':
            m.contacts = m.contacts[:1]
            m.contacts[0].istf = 7
        return m
    designs = dict(scale=1.), dict(scale=1.3)
    b = BatchSolver([new(**kw) for kw in designs], device_time=False)
    own = [CrashSolver(new(**kw), device_time=False) for kw in designs]
    apart = off = touch = 0.
    for _ in range(1000):
        n = b.inc
        b.step()
        if b.inc == n:                                                     # the end time
            break
        for v, s in zip(b.views, own):
            s.step(b.dt_prev)
            off = max(off, abs(v.dt_own / s.dt - 1.))
        touch = max(touch, max(float(p.pold.max()) for p in own[0].model.contacts[0].passes))
        apart = max(apart, abs(b.views[0].dt_own / b.views[1].dt_own - 1.))
    assert apart > 1e-3 and touch > 0. and 50 < b.inc < 900
    for v, s in zip(b.views, own):
        assert float((v.u - s.u).abs().max()) < 1e-8 * float(s.u.abs().max())
    assert off < 1e-9


def test_device_time_refuses_the_law_of_the_increment():
    r"""Faces alone with ``istf=8``, compiled: the device-time mode, which CUDA takes without being asked, does not follow the increment. It ran with the stiffness of the
    set-up, 12 % off in the displacements of this model"""
    from crashproof.explicit.solver import CrashSolver
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'verif', 'crash', 'matrix'))
    import matrix
    import ways

    def new():
        m = ways.new({**matrix.BASE, 'contact': 'increment'}, 'compiled')
        del m.contacts[1:]
        return m
    ok, why = CrashSolver(new()).device_time_support()
    assert not ok and 'istf = 8' in why
    with pytest.raises(ValueError, match='istf = 8'):
        CrashSolver(new(), device_time=True)
