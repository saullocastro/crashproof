"""Force-based rupture of the kinematic tied interface (:class:`crashproof.explicit.tied.TieRupture`)

- no rupture below the criterion: identical run to the tie without rupture;
- lap joint pulled in shear: the ties release, the masses go back to the secondary nodes
  (total mass kept), the joint force drops to zero, energy balance;
- the criterion on the normal side of the tie (compression does not break it) and the filter.
"""
import math
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from crashproof.explicit.model import CrashModel, Prescribed  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402
from crashproof.explicit.tied import TiedType2, TieRupture  # noqa: E402


def plate(nx, ny, L, W, x0=0., z=0., off=0):
    xs, ys = np.linspace(x0, x0 + L, nx + 1), np.linspace(0, W, ny + 1)
    P = np.array([[x, y, z] for y in ys for x in xs])
    conn = np.array([[j * (nx + 1) + i, j * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i + 1,
                      (j + 1) * (nx + 1) + i] for j in range(ny) for i in range(nx)]) + off
    return P, conn


def lap_model(rupture, vdir=(1., 0., 0.), T=1.5e-3, v=300.):
    from crashproof.explicit.plane_stress import ElasticPlaneStress
    from crashproof.explicit.shell4 import Shell4
    P1, c1 = plate(6, 4, 30., 20.)
    P2, c2 = plate(6, 4, 30., 20., x0=20., z=1., off=len(P1))
    X = np.vstack([P1, P2])
    sec = len(P1) + np.where(P2[:, 0] <= 30. + 1e-9)[0]
    tie = TiedType2(sec, c1, dsearch=1.5, rupture=rupture)
    mat = ElasticPlaneStress(210000., 0.3, 7.85e-9)
    left = np.where(np.isclose(P1[:, 0], 0.))[0]
    right = len(P1) + np.where(np.isclose(P2[:, 0], 50.))[0]
    model = CrashModel(X, rot=np.ones(len(X), bool), blocks=[Shell4(c1, 1., mat), Shell4(c2, 1., mat)],
                       rigid=[tie], T=T,
                       prescribed=[Prescribed(left, (0, 1, 2, 3, 4, 5)),
                                   Prescribed(right, (0, 1, 2, 3, 4, 5), kind='velocity',
                                              value=v * np.array(list(vdir) + [0, 0, 0.]))])
    return model, tie, right


def run(model, right):
    s = CrashSolver(model)
    m0 = float(s.mass.sum())
    F = []
    while s.t < model.T * (1 - 1e-12):
        s.step()
        F.append(float(s.rf[right, 0].sum()))
    return s, m0, np.array(F)


def test_no_rupture_below_criterion_is_identical():
    r"""With strengths far above the tie forces the run is bitwise equal to that of the tie without
    rupture; the criterion is evaluated and no tie breaks."""
    m1, t1, r1 = lap_model(None, T=3e-4)
    m2, t2, r2 = lap_model(TieRupture(fn_max=1e12, fs_max=1e12), T=3e-4)
    s1, _, F1 = run(m1, r1)
    s2, _, F2 = run(m2, r2)
    assert torch.equal(s1.u, s2.u)
    assert bool(t2.tied.all()) and float(t2.crit.max()) > 0.


def test_lap_shear_rupture_releases_and_keeps_mass():
    """The brittle release of single nodes excites the highest mode of the mesh, for which the
    energy measure of central differences is poor near the stability limit (38 % at dt factor 0.9
    here): the balance is checked at dt factor 0.3, to 1 % (0.49 %, 0.04 % at half the increment; masses and inertias are restored exactly)"""
    model, tie, right = lap_model(TieRupture(fn_max=800., fs_max=600., filter=0.5))
    model.dt_factor = 0.3
    s, m0, F = run(model, right)
    assert not bool(tie.tied.any())
    assert np.all(np.isfinite(tie.t_release.numpy()))
    assert math.isclose(float(s.mass.sum()), m0, rel_tol=1e-12)
    assert bool(s.ke_mask[tie.sec].all())
    assert F.max() > 1000.
    assert float(tie.fsec.abs().max()) == 0.             # the released ties carry nothing
    E = s.E
    assert abs(E['ALLWK'] - E['ALLIE'] - E['ALLKE']) < 0.01 * E['ALLWK']


def test_criterion_side_and_compression():
    """Normal force towards the main surface (compression) does not break a tie, away from it
    (tension, the side of the initial offset) does; shear with the quadratic interaction"""
    model, tie, right = lap_model(TieRupture(fn_max=100., fs_max=200.), T=1e-6)
    s = CrashSolver(model)
    s.step()
    ns = len(tie.sec)
    nrm = torch.zeros(ns, 3, dtype=torch.float64)
    nrm[:, 2] = 1.
    assert bool((tie.side == 1).all())
    f = torch.zeros(ns, 3, dtype=torch.float64)
    f[:, 2] = -1e4
    tie._check_rupture(s, f, nrm)
    assert bool(tie.tied.all())
    f[:, 2] = 70.
    f[:, 0] = 150.                                     # 0.49 + 0.5625 > 1 for the first half
    f[ns // 2:, 0] = 100.                              # 0.49 + 0.25 < 1
    m0 = float(s.mass.sum())
    tie._check_rupture(s, f, nrm)
    assert not bool(tie.tied[:ns // 2].any()) and bool(tie.tied[ns // 2:].all())
    assert np.allclose(tie.crit[ns // 2:].numpy(), 0.49 + 0.25)
    assert math.isclose(float(s.mass.sum()), m0, rel_tol=1e-12)
