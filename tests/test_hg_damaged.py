r"""Membrane hourglass stiffness of :class:`Shell4` on the damaged moduli (``set_hg_damaged``).

* undamaged element: bitwise equal to the default (factors 1);
* a 0 ply with its matrix fully damaged (``dv`` of matrix tension and compression 1): the
  elastic hourglass force of the mode across the fibres (y) falls to the floor times the
  undamaged one, the mode along the fibres (x) keeps it up to the Poisson factor
  `1 - \nu_{12}\nu_{21}` of `Q_{11}`;
* a load - damage - unload cycle of the y mode gives back at most the stored energy (secant
  scaling: no energy created);
* errors for blocks and materials the option does not cover; such blocks are not fused.
"""
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from crashproof.explicit import fused_shell  # noqa: E402
from crashproof.explicit.composite import LayeredSection, Ply  # noqa: E402
from crashproof.explicit.model import CrashModel  # noqa: E402
from crashproof.explicit.ply_damage import SV, HashinCriterion, PlyDamage  # noqa: E402
from crashproof.explicit.shell4 import ElasticPlaneStress, Shell4, ShellQEPH, set_hg_damaged  # noqa: E402

X = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]])
G = np.array([1., -1., 1., -1.])


class _State:
    def __init__(self, u, v):
        tt = lambda a: torch.as_tensor(np.asarray(a, float), dtype=torch.float64)
        self.X0, self.u, self.v, self.w = tt(X), tt(u), tt(v), tt(0 * v)
        self.nn = 4
        self.dev, self.dtype = torch.device('cpu'), torch.float64
        self.fint = torch.zeros(4, 3, dtype=torch.float64)
        self.mint = torch.zeros(4, 3, dtype=torch.float64)


def _block(on, floor=0.01):
    cr = HashinCriterion(2200., 1200., 60., 150., 80., 75.)
    mat = PlyDamage(135000., 9000., 0.3, 5000., 1.6e-9, cr, (12., 10., 0.6, 1.2), G13=5000., G23=3500.)
    sec = LayeredSection([Ply(0.25, 0., mat, npt=2)], rule='gauss')
    b = Shell4([[0, 1, 2, 3]], 0.25, sec, N=sec.N)
    m = CrashModel(X0=X, rot=np.ones(4, bool), blocks=[b], T=1.)
    if on:
        assert set_hg_damaged(m, floor=floor) == [0]
    b.setup(_State(0 * X, 0 * X))
    return b


def _step(b, u, v, dt):
    u = u + v * dt
    s = _State(u, v)
    b.forces(s, dt)
    return u, s.fint.numpy()


def _damage_matrix(b):
    sv = b.sv.clone()
    sv[..., SV['dv'].start + 2] = 1.
    sv[..., SV['dv'].start + 3] = 1.
    b.sv = sv


def _v(mode, a=1e-2):
    v = np.zeros((4, 3))
    v[:, mode] = a * G
    return v


def test_undamaged_equals_default():
    v = _v(0) + _v(1, 2e-2) + _v(2, 3e-3)
    b0, b1 = _block(False), _block(True)
    u0 = u1 = np.zeros((4, 3))
    for _ in range(30):
        u0, f0 = _step(b0, u0, v, 1e-7)
        u1, f1 = _step(b1, u1, v, 1e-7)
        assert np.array_equal(f0, f1)
    assert float(b0.ehg[0]) == float(b1.ehg[0]) > 0


@pytest.mark.parametrize('mode, ratio', [(0, 1. - 0.3 * 0.3 * 9000. / 135000.), (1, 0.01)])
def test_force_scaled_across_fibres(mode, ratio):
    out = []
    for on in (False, True):
        b = _block(on)
        u = np.zeros((4, 3))
        for _ in range(20):
            u, _f = _step(b, u, _v(mode), 1e-7)
        _damage_matrix(b)
        u, f = _step(b, u, 0 * u, 1e-7)          # no rate: elastic hourglass force only
        out.append(f[:, mode])
    assert np.abs(out[0]).max() > 0
    assert np.allclose(out[1], ratio * out[0], rtol=1e-12, atol=0.)


def test_cycle_creates_no_energy():
    """Load the y mode, damage the matrix, unload to q = 0: the hourglass work stays at least
    the stored part lost by the damage (nothing given back beyond 1 % of it)"""
    b = _block(True)
    u = np.zeros((4, 3))
    for _ in range(50):
        u, _f = _step(b, u, _v(1), 1e-7)
    e_peak = float(b.ehg[0])
    _damage_matrix(b)
    u, _f = _step(b, u, 0 * u, 1e-7)               # the damage acts at rest
    for _ in range(50):
        u, _f = _step(b, u, -_v(1), 1e-7)
    assert np.abs(u[:, 1]).max() < 1e-15
    e_end = float(b.ehg[0])
    # stored 1/2 K q^2 at the peak (elastic only, no rate at the turn); 1 % of it remains
    assert e_peak > 0 and 0.99 * e_peak * (1. - 1e-9) <= e_end <= e_peak * 1.0001


def test_errors_and_not_fused():
    mat = ElasticPlaneStress(210000., 0.3, 7.85e-9)
    b = Shell4([[0, 1, 2, 3]], 1., mat, N=3)
    m = CrashModel(X0=X, rot=np.ones(4, bool), blocks=[b], T=1.)
    with pytest.raises(ValueError):
        set_hg_damaged(m, blocks=[0])
    bq = _block(False)
    mq = CrashModel(X0=X, rot=np.ones(4, bool), blocks=[ShellQEPH([[0, 1, 2, 3]], 0.25, bq.material,
                                                                   N=bq.N)], T=1.)
    with pytest.raises(ValueError):
        set_hg_damaged(mq, blocks=[0])
    with pytest.raises(ValueError):
        set_hg_damaged(mq, floor=2.)
    b2 = _block(True)
    assert not fused_shell.supported(b2)
