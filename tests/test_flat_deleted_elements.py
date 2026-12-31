r"""Solid elements that are deleted and then pressed flat, or whose nodes meet: no force and no energy, in every implementation

The deformation gradient of such an element is singular and has no rotation. An element without stiffness must not send that to its nodes."""
import types
import warnings

import numpy as np
import pytest
import torch

from crashproof.explicit.fused_shell import fuse_model
from crashproof.explicit.hex8r import Hex8R
from crashproof.explicit.model import Amplitude, CrashModel, Prescribed
from crashproof.explicit.plane_stress import JohnsonCookHardening
from crashproof.explicit.solid_materials import J2JohnsonCookSolid
from crashproof.explicit.solver import CrashSolver
from crashproof.explicit.tetpenta import Penta6, Tet4, Tet10M
from crashproof.explicit.tshell import TShell8

CUBE = np.array([[0., 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]])
TET = CUBE[[0, 1, 3, 4]]
TET10 = np.concatenate([TET, [(TET[a] + TET[b]) / 2 for a, b in ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3))]])


def steel(E=73., a=.42, eps_max=np.inf):
    return J2JohnsonCookSolid(E, .33, 2.7e-6, JohnsonCookHardening(a=a, b=.1, n=.7, c=.02, eps_dot0=1e-3, eps_max=eps_max))


KINDS = {'hex-physical': (CUBE, Hex8R, dict(hourglass='physical')),
         'hex-jaumann': (CUBE, Hex8R, dict(hourglass='stiffness', stress_update='jaumann')),
         'hex-viscous': (CUBE, Hex8R, dict(hourglass='viscous', bv_form='radioss', bv_energy='trapezoid')),
         'hex-none': (CUBE, Hex8R, dict(hourglass='none', length='radioss')),
         'tet4': (TET, Tet4, dict(stress_update='corotational')),
         'tet4-nodal': (TET, Tet4, dict(stress_update='corotational', pressure='nodal')),
         'tet4-jaumann': (TET, Tet4, dict(stress_update='jaumann', bv_form='radioss')),
         'tet10': (TET10, Tet10M, dict(stress_update='corotational', bv_form='radioss')),
         'penta': (CUBE[[0, 1, 2, 4, 5, 6]], Penta6, dict(stress_update='corotational', bv_form='radioss')),
         'tshell': (CUBE, TShell8, {})}
SHAPES = {'flat': lambda x: x * torch.tensor([1., 1., 0.]), 'line': lambda x: x * torch.tensor([1., 0., 0.]), 'point': lambda x: 0. * x}


def forces(kind, how, shape, n=9):
    r"""Forces and energies of ``n`` separate elements, the fifth one deleted and given the ``shape``"""
    q, cls, opt = KINDS[kind]
    X = np.concatenate([q * 5. + [0., 12. * k, 0.] for k in range(n)])
    X[4 * len(q):5 * len(q)] = q * 5.                   # at the origin: exactly flat
    b = cls(np.arange(len(X)).reshape(n, -1), steel(), **opt)
    r, T = np.random.default_rng(1), torch.as_tensor
    s = types.SimpleNamespace(dev=torch.device('cpu'), dtype=torch.float64, nn=len(X), X0=T(X), u=torch.zeros(len(X), 3, dtype=torch.float64),
                              v=T(r.standard_normal(X.shape)), fint=torch.zeros(len(X), 3, dtype=torch.float64))
    if how != 'torch':
        fuse_model(types.SimpleNamespace(blocks=[b]), strict=True)
    b.setup(s)
    if how not in ('torch', 'compiled'):
        try:
            b.isa = how
        except RuntimeError:
            pytest.skip('%s is not available' % how)
    e = slice(4 * len(q), 5 * len(q))
    for k in range(4):
        s.u = s.u + 1e-4 * s.v
        if k == 2:
            b.active[4] = False
        if k >= 2:
            s.u[e] = SHAPES[shape](s.X0[e]) - s.X0[e]
        s.fint = torch.zeros_like(s.X0)
        b.forces(s, 1e-4)
    return s.fint.reshape(n, -1), b


@pytest.mark.parametrize('shape', SHAPES)
@pytest.mark.parametrize('kind, how', [(k, h) for k in KINDS for h in ('torch', 'compiled') + (('scalar',) if k[:3] in ('hex', 'tet') else ())])
def test_no_force(kind, how, shape):
    f, b = forces(kind, how, shape)
    assert not bool(b.active[4]) and int(b.active.sum()) == 8
    assert float(f[4].abs().max()) == 0. and float(f[5].abs().max()) > 0.
    for k in ('eint', 'evd', 'ehg', 'sig', 'sv', 'hgs'):
        if isinstance(getattr(b, k, None), torch.Tensor):
            assert torch.isfinite(getattr(b, k)).all(), k


@pytest.mark.parametrize('compiled', [False, True])
@pytest.mark.parametrize('kind', ['hex', 'tet'])
def test_eroded_layer_pressed_flat(kind, compiled):
    r"""A weak layer on a strong one fails while a plate presses it down to thickness zero; the run goes on with the strong one"""
    X = np.concatenate([CUBE, CUBE[4:] + [0, 0, 1]])
    low, up = np.arange(8)[None], np.arange(4, 12)[None]
    if kind == 'tet':
        five = np.array([[0, 1, 3, 4], [1, 2, 3, 6], [1, 4, 5, 6], [3, 4, 6, 7], [1, 3, 4, 6]])
        low, up = low[0][five], up[0][five]
    mk = Hex8R if kind == 'hex' else lambda c, m: Tet4(c, m, stress_update='corotational')
    press = [Prescribed(np.arange(4), (0, 1, 2)), Prescribed(np.arange(4, 8), (2,)),
             Prescribed(np.arange(8, 12), (2,), 'displacement', -1., Amplitude('table', [0., .01, 1.], [0., 1., 1.]))]
    m = CrashModel(X, blocks=[mk(low, steel()), mk(up, steel(20., .02, .05))], prescribed=press, T=.012)
    if compiled:
        fuse_model(m)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        s = CrashSolver(m)
        while s.t < .012:
            s.step()
    assert not bool(m.blocks[1].active.any()) and bool(m.blocks[0].active.all())
    assert float((s.X0 + s.u)[8:, 2].sub(1.).abs().max()) < 1e-12
    assert torch.isfinite(s.u).all() and torch.isfinite(s.v).all()
    assert all(np.isfinite(v) for v in s.E.values())
