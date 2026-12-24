r"""Booking of the bulk viscosity work of the solid blocks (``bv_energy``).

``'trapezoid'`` books the work with `(q^n + q^{n+1})/2`, the work of the nodal forces; ``'end'``
(default) with `q^{n+1}`. Checked for every solid block, torch and compiled (CPU):

- a block of elements compressed by a velocity step (`q` jumps at the first increments): the
  internal energy equals the trapezoidal work of the nodal forces with ``'trapezoid'``, not with
  ``'end'``; the motion is the same;
- compiled = torch to round-off with ``'trapezoid'`` (cases ``*_bvt`` of ``check_solid.py``).
"""
import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'verif', 'crash', 'fused'))

check_solid = pytest.importorskip('check_solid')
from crashproof.explicit import fused_solid  # noqa: E402
from crashproof.explicit.hex8r import ElasticSolid, Hex8R  # noqa: E402
from crashproof.explicit.model import CrashModel, Prescribed  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402
from crashproof.explicit.tetpenta import Penta6, Tet4, Tet10M, box_mesh  # noqa: E402
from crashproof.explicit.tshell import TShell8  # noqa: E402

BVT = [k for k in check_solid.CASES if k.endswith('_bvt')]
KINDS = ['hex', 'hex_abaqus', 'tshell', 'tet4', 'tet4_nodal', 'tet10', 'penta6']


def _block(kind, bv_energy):
    mat = ElasticSolid(210000., 0.3, 7.85e-9)
    kw = dict(bv_energy=bv_energy)
    if kind in ('hex', 'hex_abaqus', 'tshell'):
        X, conn, _ = check_solid.mesh(1, 1, 1)
        if kind == 'tshell':
            return X, TShell8(conn, mat, **kw)
        if kind == 'hex_abaqus':
            kw.update(bv_form='abaqus', bulk_viscosity=(0.06, 1.2))
        return X, Hex8R(conn, mat, **kw)
    cls, tag = {'tet4': (Tet4, 'tet4'), 'tet4_nodal': (Tet4, 'tet4'), 'tet10': (Tet10M, 'tet10'),
                'penta6': (Penta6, 'penta6')}[kind]
    if kind == 'tet4_nodal':
        kw['pressure'] = 'nodal'
    X, conn = box_mesh(1, 1, 1, (1., 1., 1.), tag)
    return X, cls(conn, mat, **kw)


def _shock(kind, bv_energy, fused=False, n=12, v=2e3):
    r"""Uniform compression at the velocity gradient ``-v`` per mm for ``n`` increments, from rest (`q`
    jumps in the first increment): work of the nodal forces, internal energy, viscous energy,
    displacements. ``v`` is small (1.6e-4 strain per increment), so that the finite-strain error of
    the elastic energy stays below the difference between the two bookings"""
    X, b = _block(kind, bv_energy)
    if fused:
        m = CrashModel(X0=X, blocks=[b], T=1.)
        assert fused_solid.fuse_solids(m, strict=True) == (1, [])
    vel = np.zeros_like(X)
    vel[:, 2] = -v * X[:, 2]
    m = CrashModel(X0=X, blocks=[b], T=1., dt_factor=0.5,
                   prescribed=[Prescribed(np.arange(len(X)), (0, 1, 2), 'velocity', vel)])
    s = CrashSolver(m)
    f0, u0, W = s.fint.clone(), s.u.clone(), 0.
    for _ in range(n):
        s.step()
        W += float((0.5 * (f0 + s.fint) * (s.u - u0)).sum())
        f0, u0 = s.fint.clone(), s.u.clone()
    return W, float(b.eint.sum()), float(b.evd.sum()), s.u


@pytest.mark.parametrize('fused', [False, True])
@pytest.mark.parametrize('kind', KINDS)
def test_trapezoid_books_the_work_of_the_forces(kind, fused):
    r"""``'trapezoid'`` books the work of the nodal forces, ``'end'`` does not; the motion is the same

    The error of the internal energy against the trapezoidal work of the nodal forces is round-off
    (1e-12 of the work; the strain of an increment is that of its middle configuration).
    The energies without the viscous part agree to 1e-12 between the two bookings."""
    W, ie, vd, u = _shock(kind, 'trapezoid', fused)
    We, iee, vde, ue = _shock(kind, 'end', fused)
    assert torch.equal(u, ue) and W == We
    assert vde > 1.01 * vd > 0.
    assert abs(ie - W) < 1e-12 * abs(W) and abs(iee - W) > 1e-6 * abs(W)
    assert ie - vd == pytest.approx(iee - vde, rel=1e-12)      # only the viscous part differs


@pytest.mark.parametrize('name', BVT)
def test_compiled_equals_torch(name):
    r"""Compiled solid blocks against the torch blocks with ``bv_energy='trapezoid'``, to 1e-12

    At most 400 increments of the ``*_bvt`` cases of ``check_solid.py``: whole histories and end
    states, or, for the cantilever, single increments evaluated from the same state. The stored
    viscous pressure ``qold0`` must be among the compared states."""
    if name.startswith('cant'):
        d, _ = check_solid.one_increment(check_solid.CASES[name], 400)
        bad = {k: v for k, v in d.items() if not k.startswith('sens_') and v > 1e-12}
    else:
        d, _, _ = check_solid.run_pair(check_solid.CASES[name], 400)
        bad = {k: v for k, v in d.items() if not isinstance(v, str) and v > 1e-12}
    assert 'qold0' in d and not bad, (name, bad)


def test_reasons_and_values():
    r"""``'trapezoid'`` has a compiled version; an unknown ``bv_energy`` is refused

    ``why_not`` names ``bv_energy`` for a value set after the construction, and the constructor of
    every solid block raises ``ValueError``."""
    X, b = _block('hex', 'trapezoid')
    assert fused_solid.why_not(b) == ''
    b.bv_energy = 'other'
    assert 'bv_energy' in fused_solid.why_not(b)
    for kind in KINDS:
        with pytest.raises(ValueError, match='bv_energy'):
            _block(kind, 'other')


@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a GPU')
@pytest.mark.parametrize('name', [k for k in BVT if not k.startswith('cant')])
def test_cuda(name):
    r"""Compiled CUDA blocks against the torch blocks with ``'trapezoid'``, to 1e-12 relative

    At most 400 increments with deterministic sums, both runs on the GPU."""
    from crashproof.explicit.determinism import set_deterministic
    prev = set_deterministic(True)
    try:
        d, _, _ = check_solid.run_pair(check_solid.CASES[name], 400, 'cuda')
    finally:
        set_deterministic(prev)
    bad = {k: v for k, v in d.items() if not isinstance(v, str) and v > 1e-12}
    assert not bad, (name, bad)
