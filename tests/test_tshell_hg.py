r"""TShell8: stabilisation in plasticity (``hg_plastic``, ``hg_min``) and the element length passed
to the failure criteria (``charlen_source``)."""
import math
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from crashproof.explicit.model import CrashModel, Prescribed, Amplitude  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402
from crashproof.explicit.hex8r import ElasticSolid, hourglass_vectors  # noqa: E402
from crashproof.explicit.tshell import TShell8  # noqa: E402
from crashproof.explicit.solid_materials import J2JohnsonCookSolid  # noqa: E402
from crashproof.explicit.plane_stress import JohnsonCookHardening  # noqa: E402

E, NU, RHO = 210000., 0.3, 7.85e-9


def _mesh(nx, ny, size):
    xs, ys = (np.linspace(0, s, n + 1) for s, n in zip(size[:2], (nx, ny)))
    idx = lambda i, j, k: (k * (ny + 1) + j) * (nx + 1) + i
    X = np.array([[x, y, z] for z in (0., size[2]) for y in ys for x in xs])
    conn = [[idx(i, j, 0), idx(i + 1, j, 0), idx(i + 1, j + 1, 0), idx(i, j + 1, 0),
             idx(i, j, 1), idx(i + 1, j, 1), idx(i + 1, j + 1, 1), idx(i, j + 1, 1)]
            for j in range(ny) for i in range(nx)]
    return X, np.array(conn)


def j2():
    return J2JohnsonCookSolid(E, NU, RHO, JohnsonCookHardening(a=300., b=500., n=1.))


def strip(material, v=4e3, T=1.5e-4, N=3, **kw):
    r"""Solid-shell strip 20 x 4 x 0.5 mm (10 x 2 elements, distorted in the plane), clamped at
    x = 0, tip velocity pulse in z with some twist"""
    X, conn = _mesh(10, 2, (20., 4., 0.5))
    rng = np.random.default_rng(6)
    inner = (X[:, 0] > 0) & (X[:, 0] < 20)
    X[inner, :2] += 0.1 * rng.standard_normal((int(inner.sum()), 2))
    fix = np.nonzero(X[:, 0] == 0.)[0]
    tip = np.nonzero(X[:, 0] == 20.)[0]
    blk = TShell8(conn, material, N=N, **kw)
    amp = Amplitude('table', t=np.array([0., T / 4, T / 2, T]), f=np.array([0., 1., 0., 0.]))
    vz = np.where(X[tip, 1] > 2., 1., 0.6)[:, None] * np.array([[0.1, 1.]]) * v
    pres = [Prescribed(fix, (0, 1, 2)), Prescribed(tip, (1, 2), 'velocity', vz, amp)]
    s = CrashSolver(CrashModel(X0=X, blocks=[blk], prescribed=pres, T=T, dt_factor=0.9))
    while s.t < T * (1 - 1e-12):
        s.step()
    return s, blk


def test_defaults():
    r"""Defaults of the stabilisation: ``hg_plastic`` is ``'tangent'`` and ``hg_min`` 0.03; an
    unknown ``hg_plastic`` raises ``ValueError``."""
    b = TShell8(np.arange(8)[None], ElasticSolid(E, NU, RHO))
    assert b.hg_plastic == 'tangent' and b.hg_min == 0.03
    with pytest.raises(ValueError):
        TShell8(np.arange(8)[None], ElasticSolid(E, NU, RHO), hg_plastic='secant')


def test_tangent_leaves_elastic_runs_unchanged():
    """ElasticSolid and a J2 material that stays elastic: 'tangent' is bitwise 'elastic'"""
    for mk, v in ((lambda: ElasticSolid(E, NU, RHO), 4e3), (j2, 20.)):
        s1, b1 = strip(mk(), v=v, hg_plastic='elastic')
        s2, b2 = strip(mk(), v=v, hg_plastic='tangent', hg_min=0.05)
        assert torch.equal(s1.u, s2.u) and torch.equal(b1.hgs, b2.hgs) and torch.equal(b1.eint, b2.eint)


def test_tangent_softer_in_plasticity():
    r"""Plastic strip: the stabilisation gets softer with a smaller ``hg_min``, from ``'elastic'`` (equal to
    ``hg_min`` 1) to the default. How much depends on the plastic zone, so only the order is asserted; the
    size is checked on one element (:func:`test_tangent_ratio_of_one_element`)."""
    s1, b1 = strip(j2(), hg_plastic='elastic')
    s2, b2 = strip(j2())
    assert float(b1.edis.sum()) > 0.
    h = [float(b.hgs.abs().sum()) for b in (b2, strip(j2(), hg_min=0.3)[1], strip(j2(), hg_min=1.)[1], b1)]
    assert h[0] < h[1] < h[2] and h[2] == pytest.approx(h[3], rel=1e-12)
    assert float(b2.ehg.sum()) < float(b1.ehg.sum())


def test_tangent_ratio_of_one_element():
    r"""One element stretched at constant volume with a small hourglass velocity: once every point is
    plastic the hourglass stress grows with ``hg_min`` times the elastic modulus

    The tangent shear modulus `H / (3 G + H) G = 0.002 G` across the flow direction is below the bound
    ``hg_min = 0.03``, which therefore is the ratio of the increments with ``'tangent'`` and ``'elastic'``."""
    X = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, .5], [1, 0, .5], [1, 1, .5], [0, 1, .5]], float)
    v = X * [100., -50., -50.]
    v[:, 0] += 0.1 * hourglass_vectors()[2]
    out = []
    for hp in ('elastic', 'tangent'):
        b = TShell8(np.arange(8)[None], j2(), N=3, hg_plastic=hp, dn=0.)
        s = CrashSolver(CrashModel(X0=X, blocks=[b], prescribed=[Prescribed(np.arange(8), (0, 1, 2), 'velocity', v)], T=1e-4))
        first = None
        while s.t < 1e-4 * (1 - 1e-12):
            s.step()
            if first is None and float(b.sv[0, :, 0].min()) > 1e-4:
                first = b.hgs.clone()
        out.append(float((b.hgs - first).abs().max()))
    assert out[1] / out[0] == pytest.approx(0.03, rel=1e-3)


def test_modulus_is_thickness_mean_within_bounds():
    """_hg_modulus: G for elastic elements, the weighted mean of the point moduli (each in
    [hg_min G, G]) otherwise"""
    mat = j2()
    G = mat.G
    b = TShell8(np.arange(8)[None].repeat(3, 0), mat, N=3, hg_min=0.1)
    b.wt = torch.as_tensor(b.w, dtype=torch.float64)
    ne, N = 3, 3
    deps = torch.zeros(ne, N, 6, dtype=torch.float64)
    deps[..., 0] = 1e-3
    deps[..., 1] = deps[..., 2] = -0.5e-3
    so = torch.zeros(ne, N, 6, dtype=torch.float64)
    so[1, 0, 0] = so[2, :, 0] = 300.                 # yield at the points
    sv = mat.sv0(ne * N).to(torch.float64)
    sn, svn, den = mat.update(deps.reshape(-1, 6), so.reshape(-1, 6), sv, 1e-7)
    act = torch.ones(ne, dtype=torch.bool)
    Gh = b._hg_modulus(deps, so, sn.reshape(ne, N, 6), den.reshape(ne, N), act)
    assert float(Gh[0]) == G                          # elastic: exactly G
    assert 0.1 * G * (1. - 1e-12) <= float(Gh[2]) < float(Gh[1]) < G
    # point 0 of element 1 plastic: mean of (G_0, G, G) with the weights
    Gk = TShell8._hg_modulus.__globals__['Hex8R']._hg_modulus(
        b, deps[1], so[1], sn.reshape(ne, N, 6)[1], den.reshape(ne, N)[1], torch.ones(N, dtype=torch.bool))
    ref = float((Gk * b.wt).sum() / b.wt.sum())
    assert abs(float(Gh[1]) - ref) < 1e-12 * G
    b.hg_plastic = 'elastic'
    assert b._hg_modulus(deps, so, sn, den, act) == G


class _Recorder:
    r"""J2 material that records the ``charlen`` it receives"""

    def __init__(self, src):
        self.m = j2()
        self.charlen_source = src
        self.seen = []
        for k in ('rho', 'wave_modulus', 'nsv', 'G', 'nu', 'E', 'K'):
            setattr(self, k, getattr(self.m, k))

    def sv0(self, n=None):
        return self.m.sv0(n)

    def update(self, deps, sig_old, sv, dt, charlen=None):
        self.seen.append(charlen)
        return self.m.update(deps, sig_old, sv, dt)


@pytest.mark.parametrize('src', ['volume', 'area', 'timestep', None])
def test_charlen_passed(src):
    r"""Element length that a material receives, against the closed forms for a box a x b x t.

    ``'volume'`` gives ``(a b t)^(1/3)``, ``'area'`` gives ``sqrt(a b)``, ``'timestep'`` the
    length of the time step (tolerance 1e-12, round-off); without ``charlen_source`` the
    material gets ``None``."""
    a, b_, t = 3., 2., 0.4
    X = (np.stack(np.meshgrid([0, 1], [0, 1], [0, 1], indexing='ij'), -1).reshape(-1, 3)).astype(float)
    order = [0, 4, 6, 2, 1, 5, 7, 3]                   # (x, y, z) corners -> /BRICK numbering
    X = X[order] * [a, b_, t]
    mat = _Recorder(src)
    blk = TShell8(np.arange(8)[None], mat, N=2)
    s = CrashSolver(CrashModel(X0=X, blocks=[blk], prescribed=[Prescribed(np.arange(4), (0, 1, 2))],
                               v0=np.zeros((8, 3)), T=1., dt_factor=0.9))
    s.step()
    lc = mat.seen[-1]
    if src is None:
        assert lc is None
        return
    assert lc.shape == (2,)
    ref = {'volume': (a * b_ * t) ** (1. / 3.), 'area': math.sqrt(a * b_),
           'timestep': float(blk.char_length()[0])}[src]
    assert torch.allclose(lc, torch.full_like(lc, ref), rtol=1e-12)


def test_charlen_with_failure_material():
    """FailureMaterial (3D) on TShell8: the size function of /FAIL/TAB1 gets V^(1/3)"""
    from crashproof.explicit.failure import FailureMaterial, TabulatedFailure
    fm = FailureMaterial(j2(), [TabulatedFailure([([-1., 1.], [0.2, 0.2])], size_fn=([0., 1., 4.], [1., 1., 0.5]),
                                                 el_ref=1.)], npts=2)
    assert fm.charlen_source == 'volume'
    X = np.array([[0, 0, 0], [2, 0, 0], [2, 2, 0], [0, 2, 0], [0, 0, .5], [2, 0, .5], [2, 2, .5], [0, 2, .5]], float)
    blk = TShell8(np.arange(8)[None], fm, N=2)
    s = CrashSolver(CrashModel(X0=X, blocks=[blk], prescribed=[Prescribed(np.arange(4), (0, 1, 2))],
                               v0=np.zeros((8, 3)), T=1., dt_factor=0.9))
    s.step()
    lc = blk.sv[0, :, blk.material.i_lc]
    assert torch.allclose(lc, torch.full_like(lc, 2.0 ** (1. / 3.)), rtol=1e-12)
