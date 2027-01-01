r"""
Friction of the general contact of Abaqus decks (:mod:`test_friction_general_contact`)
======================================================================================

:func:`crashproof.explicit.increment_penalty.stick_slip` against the shear forces that Abaqus/Explicit 2021 gives for a prescribed motion, and plates that land with
friction (``verif/crash/friction``).
"""
import json
import os
import sys

import numpy as np
import pytest
import torch

HERE = os.path.join(os.path.dirname(__file__), '..', 'verif', 'crash', 'friction')
sys.path.insert(0, HERE)
import given_slip  # noqa: E402
import landing  # noqa: E402

from crashproof.explicit.increment_penalty import stick_slip  # noqa: E402

with open(os.path.join(HERE, 'observed.json')) as h:
    OBSERVED = json.load(h)


@pytest.fixture(autouse=True)
def _f64():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


@pytest.mark.parametrize('name', sorted(OBSERVED))
def test_shear_force_of_a_given_motion(name):
    r"""Stiffness, limit, damping and the loss with the contact: every frame of Abaqus, 1e-6 of the peak"""
    D = {k: np.array(v) for k, v in OBSERVED[name].items()}
    ref = {k: np.array(v) for k, v in OBSERVED['C3 push'].items()}
    k = ref['n'][60] / ref['p'][60]
    j = int(np.argmax(ref['p'] > .5 * given_slip.P0))
    c = (ref['n'][j] - k * ref['p'][j]) * (ref['t'][j] - ref['t'][j - 1]) / (ref['p'][j] - ref['p'][j - 1])
    mu, xi = given_slip.PROPS[name.split()[0]]
    T = lambda *a: torch.tensor([a])
    old, n, out = torch.zeros(1, 3), T(0., 0., 1.), [0.]
    for i in range(1, len(D['t'])):
        F = old = old if D['p'][i] > 1e-12 else 0. * old
        if D['p'][i] > 1e-12:
            dt = D['t'][i] - D['t'][i - 1]
            F, old, loss, power = stick_slip(old, T(D['x'][i] - D['x'][i - 1], 0., D['p'][i - 1] - D['p'][i]), n, torch.tensor([k]), torch.tensor([c if xi else 0.]),
                                             torch.tensor([mu * k * D['p'][i]]), dt)
            assert loss >= 0. and float(F[0, 2]) == 0.
        out.append(float(F[0, 0]))
    assert np.abs(np.array(out) - D['s']).max() < 1e-6 * np.abs(D['s']).max()


@pytest.fixture(scope='module')
def runs(tmp_path_factory):
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    d = str(tmp_path_factory.mktemp('slip'))
    a = [s for s in given_slip.SCENES if s[0] == 'C3' and s[1] == 'rigid']
    text, mid = given_slip.deck(a, 'C3')
    edge, look = given_slip.deck2('C3')
    out = {c: [given_slip.crash(text, [[q] for q in mid], d, 'faces', c), given_slip.crash(edge, [g for _, g in look], d, 'edges', c)] for c in (False, True)}
    torch.set_default_dtype(old)
    return out


@pytest.mark.parametrize('kind', [0, 1], ids=['faces', 'borders'])
def test_compiled_friction_is_that_of_torch(runs, kind):
    (t, p, x, f), (t1, p1, x1, f1) = runs[False][kind], runs[True][kind]
    assert np.abs(f).max() > 0. and np.allclose(t, t1, rtol=1e-12)
    assert np.abs(f - f1).max() < 1e-9 * np.abs(f).max()


@pytest.mark.parametrize('kind', [0, 1], ids=['faces', 'borders'])
def test_contact_follows_the_rule(runs, kind):
    r"""The contact of nodes on faces and that of borders, with the stiffness that the run has: sticking with the normal stiffness (it was twice as stiff), limit without the normal damping"""
    t, p, x, f = runs[True][kind]
    j = int(np.argmax(t > 35 * given_slip.DT))                              # at rest, pressed
    k = f[j, 0, 2] / p[j, 0]
    i = int(np.argmax(p[:, 0] > .5 * given_slip.P0))
    c = (f[i, 0, 2] - k * p[i, 0]) * (t[i] - t[i - 1]) / (p[i, 0] - p[i - 1, 0])
    r = given_slip.rule(t, p[:, 0], x[:, 0], None, .3, k, c)
    assert c > 0. and np.abs(r - f[:, 0, :2]).max() < 1e-6 * np.abs(r).max()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='no CUDA device')
@pytest.mark.parametrize('kind', [0, 1], ids=['faces', 'borders'])
def test_cuda_friction_is_that_of_the_cpu(runs, tmp_path, kind):
    a = [s for s in given_slip.SCENES if s[0] == 'C3' and s[1] == 'rigid']
    text, mid = given_slip.deck(a, 'C3')
    edge, look = given_slip.deck2('C3')
    deck, nodes = [(text, [[q] for q in mid]), (edge, [g for _, g in look])][kind]
    f, f1 = runs[True][kind][3], given_slip.crash(deck, nodes, str(tmp_path), 'cuda', True, 'cuda')[3]
    assert np.abs(f - f1).max() < 1e-9 * np.abs(f).max()


#: sideways and upward velocity of landing.SCENES after the impact, mm/s, Abaqus/Explicit 2021
LANDED = ((-348.6, 2744.0), (-332.2, 2703.7), (-344.5, 2737.9), (-332.2, 2693.2), (-345.5, 2724.7), (-343.6, 2718.1), (-340.7, 2707.8), (-343.6, 2754.1))


def test_sticking_impact_gives_the_sideways_velocity_back(tmp_path):
    r"""Flat plates at 3 m/s with 0.37 m/s sideways: before the change -249 mm/s on average came back, Abaqus -341"""
    _, V = landing.crash(landing.deck(), str(tmp_path))
    side, up = (np.array([V[s][c][-1] for s in V]) for c in (0, 1))
    A = np.array(LANDED)
    assert side.mean() == pytest.approx(A[:, 0].mean(), rel=0.05) and np.abs(side - A[:, 0]).max() < 0.1 * 341.
    assert up.mean() == pytest.approx(A[:, 1].mean(), rel=0.04)
