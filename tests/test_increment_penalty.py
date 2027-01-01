r"""Contact stiffness that follows the increment, and the pin of ties without rotations, against numbers of Abaqus/Explicit 2021 (``verif/crash/contact_force``)"""
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'verif', 'crash', 'contact_force'))
import pairs  # noqa: E402
import scenes  # noqa: E402

from crashproof.explicit.increment_penalty import IncrementPenalty, capacity, eigenvalue  # noqa: E402


def test_capacity_is_the_observed_curve():
    r"""Twelve moduli over three decades on a plate of the modulus 1; `\omega^2 = 4E/((1 - \nu)\rho a^2)` of a square. With `\nu = 0` the curve is the same, with another frequency"""
    E = torch.tensor(scenes.MODULI, dtype=torch.float64)
    for nu, dt, k, rtol in ((0.3, scenes.DT, 1e12 * np.array(scenes.OBSERVED), 3e-5), (0., 8.393e-7, np.array(scenes.OBSERVED_NU0) / 8.393e-7 ** 2, 2e-3)):
        w2 = 4. * E * scenes.E0 / (scenes.RHO * 100. * (1. - nu)) * (1. if nu else 1.0756)
        ground = w2[scenes.MODULI.index(1.)] / 4.
        np.testing.assert_allclose(capacity(torch.ones_like(w2), w2, dt, eigenvalue(w2.clamp_min(ground), dt)), k, rtol=rtol)


def test_plates_from_a_deck(tmp_path):
    r"""The same through reader, torch and compiled contact"""
    a, b = scenes.stiffness(tmp_path, compiled=False), scenes.stiffness(tmp_path)
    np.testing.assert_allclose(a, scenes.OBSERVED, rtol=2e-3)
    np.testing.assert_allclose(b, a, rtol=1e-12)


@pytest.mark.parametrize('compiled', [False, True])
def test_pairs_against_the_nodal_forces_of_abaqus(compiled):
    r"""Contact force over penetration at every node of 86 scenes: shapes, places, one to sixteen nodes at a face, nodes on faces both ways, borders. The sum over the falling part; its nodes
    where each has one pair. (The force on the nodes of the target is spread over the face by other weights than in Abaqus: within 6 %.)"""
    names = np.array([n for n, v in pairs.battery().items() for _ in v])
    r = pairs.compare(compiled)
    for n, tol, total in (('shape', 4e-3, 4e-3), ('place', 2e-6, 2e-6), ('load', 2e-6, 2e-6), ('both', 6e-2, 3e-5), ('plate', 2e-2, 3e-6), ('border', 3e-2, 3e-2)):
        assert r[names == n, 0].max() < tol and r[names == n, 2].max() < total and r[names == n, 1].max() < 6e-2, n


def test_change_of_the_stiffness_keeps_the_balance():
    r"""Two pairs at one main node, whose capacity limits: half of the stiffness each. `k e (e + c_0)` stays, and a new pair gets back what it lost more than a pair with the shared stiffness"""
    class P:
        pass
    p, s, f, dt = P(), P(), dict(dtype=torch.float64), 0.5
    p.sec, p.main, p.host = torch.tensor([0, 1]), torch.tensor([[2, 2, 2, 2]]), None
    p.last = torch.zeros(2, 9, **f)
    p.last[:, 2], p.last[:, 3], p.last[:, 5:] = 1., 1., 0.25
    p.hseg = torch.tensor([0, 0])
    s.nn, s.dtype, s.dev, s.v = 3, torch.float64, torch.device('cpu'), torch.tensor([[0., 0, -.1], [0, 0, .02], [0, 0, 0]], **f)
    q = IncrementPenalty()
    q.dt, q.w2, q.mass, q.cap = dt, torch.zeros(3, **f), torch.tensor([9., 9., 1.], **f), torch.ones(3, **f)
    k0 = float(capacity(torch.ones(1, **f), torch.zeros(1, **f), dt))
    e, c0, c = torch.tensor([.1, .2], **f), torch.tensor([.05, -.01], **f), torch.tensor([.3, .3], **f)
    for new in (False, True):
        p.pold, p.kold = e.clone(), torch.full((2,), k0, **f)
        q.seen = torch.zeros(2, **f) if new else torch.ones(2, **f)
        q.slip = torch.zeros(3, 3, **f)
        q.slip[:2, 2] = -c
        q.share([p], s, dt)
        np.testing.assert_allclose(p.kold, 0.5 * k0)
        np.testing.assert_allclose(p.kold * p.pold * (p.pold + c0), k0 * e * (e + c0) + new * 0.5 * k0 * e * (c - e), rtol=1e-12)
        assert torch.equal(q.seen, torch.ones(2, **f))


def test_no_gain_of_energy_when_the_loads_change():
    r"""Seven pairs of plates that overlap, without damping: less energy at the end than at the start, and at most 5 % less (10 % before the balance was exact)"""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'verif', 'crash', 'contact_border'))
    import overlap
    s = overlap.run()[1]
    e = (s.E['ALLKE'] + s.E['ALLIE'] + sum(float(c.eelastic) for c in s.model.contacts)) / (len(overlap.SHIFTS) * .5 * 7.8e-6 * 144. * overlap.SPEED ** 2)
    assert 0.95 < e < 1.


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


def test_device_time_follows_the_increment():
    r"""Faces alone with ``istf=8``, compiled: the device-time mode, which CUDA takes without being asked, once ran with the stiffness of the set-up, 12 % off in the
    displacements of this model. Both modes have the same bits now"""
    import torch
    from crashproof.explicit.solver import CrashSolver
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'verif', 'crash', 'matrix'))
    import matrix
    import ways

    def run(mode):
        m = ways.new({**matrix.BASE, 'contact': 'increment'}, 'compiled')
        del m.contacts[1:]
        s, most = CrashSolver(m, device_time=mode), 0
        while s.t < m.T * (1. - 1e-12):
            s.step()
            most = max(most, m.contacts[0].npairs)
        return s, most
    (a, n), (b, k) = run(False), run(True)
    assert n == k > 5 and a.inc == b.inc and torch.equal(a.u, b.u) and torch.equal(a.v, b.v)


def _pressed(path, factor):
    r"""A plate that a pressure holds on a clamped plate, general contact, with ``SCALE FACTOR=factor``; units mm, kg, s"""
    from crashproof.explicit.from_abaqus import model_from_abaqus
    from crashproof.explicit.fused_contact import fuse_contacts
    from crashproof.explicit.fused_shell import fuse_model
    from crashproof.explicit.solver import CrashSolver
    L = ['*Heading', 'pressed']
    for name, b, n, w, z in (('A', 1, 4, 10., 0.), ('C', 1001, 3, 8., 1.05)):
        L += ['*Node, nset=N' + name] + ['%d, %g, %g, %g' % (b + i + (n + 1) * j, w * i + 8. * (b > 1), w * j + 8. * (b > 1), z) for j in range(n + 1) for i in range(n + 1)]
        L += ['*Element, type=S4, elset=' + name]
        L += ['%d, %d, %d, %d, %d' % ((b + i + n * j,) + tuple(b + i + p + (n + 1) * (j + q) for p, q in ((0, 0), (1, 0), (1, 1), (0, 1)))) for j in range(n) for i in range(n)]
        L += ['*Shell Section, elset=%s, material=AL' % name, '1., 5']
    L += ['*Material, name=AL', '*Density', '2.78e-6,', '*Elastic', '73e6, 0.33', '*Boundary', 'NA, 1, 6', '*Surface Interaction, name=I', '1.,',
          '*Step, nlgeom=YES', '*Dynamic, Explicit, scale factor=%g' % factor, ', 1.2e-4', '*Dload', 'C, P, 2000.', '*Contact', '*Contact Inclusions, ALL EXTERIOR',
          '*Contact Property Assignment', ', , I', '*End Step']
    path.write_text('\n'.join(L) + '\n')
    m = model_from_abaqus(str(path))
    fuse_model(m)
    fuse_contacts(m)
    return CrashSolver(m)


def test_scale_factor_does_not_change_the_stiffness(tmp_path):
    r"""The stiffness of the pairs is the same at each ``SCALE FACTOR``, as in Abaqus, and the pairs do not cut the increment

    Before the repair it grew with the inverse square of the factor; at 0.2 the pairs cut the increment to less than 1 % and stiffened again, as long as they touched."""
    k = []
    for factor in (1., 0.2):
        s = _pressed(tmp_path / 'a.inp', factor)
        dt, small, touch = s.dt, s.dt, 0
        while s.t < s.model.T * (1. - 1e-9) and small > 0.5 * dt:
            s.step()
            small, touch = min(small, s.dt), touch + (int(s.model.contacts[0].npairs) > 0)
        k.append(torch.cat([q for p in s.model.contacts[0].passes for q in (p.ks, p.km)]))
        assert small > 0.95 * dt
        assert touch > 20
    assert float(k[0].min()) > 0.
    assert float((k[1] / k[0] - 1.).abs().max()) < 1e-9
