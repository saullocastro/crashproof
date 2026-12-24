"""TYPE2 with rupture (``Spotflag`` 20-22): :class:`~crashproof.explicit.tied_rupture.TiedType2Rupture`.

- one secondary node 0.5 above a fixed square main segment, moved at constant velocity along
  the segment (shear) or away from it (tension): elastic penalty force, plateau of the force at
  the stress limit times the area (the reduction of the Reference Guide), rupture at
  ``Max_T_Dist`` / ``Max_N_Dist`` and the quadratic criterion, ``Isym`` (compression not
  limited), the work of the tie force;
- the reader: the rupture card of ``/INTER/TYPE2`` (layout of the OpenRadioss starter listing)
  on the lap-joint decks of ``verif/crash/connectors/tied/or_type2_rupture.py``.
(OpenRadioss comparison: that script; plateau -2.5 / -8.7 %, slip at rupture 2 %.)
"""
import math
import os
import sys
import warnings

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'tests'))
sys.path.insert(0, os.path.join(ROOT, 'verif', 'crash', 'connectors', 'tied'))

from crashproof.explicit.model import Amplitude, CrashModel, Prescribed  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402
from crashproof.explicit.tied_rupture import TiedType2Rupture  # noqa: E402
from test_fused_contact import Masses  # noqa: E402

K, A, SMAX, V = 10., 2., 0.5, 1.


def run(direction, smax=SMAX, rupt=2, dn_max=1e20, dt_max=0.3, isym=0, T=0.6):
    X = np.array([[-1., -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0], [0., 0., 0.5]])
    tie = TiedType2Rupture([4], np.array([[0, 1, 2, 3]]), ([0., 1e3], [smax, smax]), ([0., 1e3], [smax, smax]),
                           K, rupt=rupt, dn_max=dn_max, dt_max=dt_max, isym=isym, area=A, dsearch=1.)
    model = CrashModel(X0=X, blocks=[Masses(np.ones(5), 1e-3), tie], T=T,
                       prescribed=[Prescribed(np.arange(4), (0, 1, 2)),
                                   Prescribed(np.array([4]), (0, 1, 2), 'velocity', np.array([direction]) * V)])
    s = CrashSolver(model)
    hist = []
    while s.t < T * (1 - 1e-12):
        s.step()
        hist.append((s.t, float(tie.dn[0]), float(tie.dtg[0]), tie.f[0].clone().numpy(), bool(tie.active[0]),
                     float(tie.eint[0])))
    return s, tie, hist


def test_shear_plateau_and_rupture():
    r"""Tie force of a node moved in shear: `K \delta` in the elastic part (1e-9), then a plateau at
    the stress limit times the area (2 %, never above).

    The tie breaks within two time steps of the sliding distance 0.3 and then carries no force. Its
    energy equals the work of the force (1e-3, the trapezoidal sum over the time steps)."""
    s, tie, h = run([1., 0., 0.])
    F = np.array([np.linalg.norm(x[3]) for x in h])
    dt = np.array([x[2] for x in h])
    el = dt < 0.5 * SMAX * A / K
    # elastic: |f| = k delta_T
    assert np.allclose(F[el], K * dt[el], rtol=1e-9, atol=1e-12)
    pl = (dt > 0.15) & (dt < 0.29)
    assert np.all(np.abs(F[pl] / (SMAX * A) - 1) < 0.02) and np.all(F[pl] <= SMAX * A)
    on = np.array([x[4] for x in h])
    i = np.argmin(on)
    assert not on[-1] and dt[i] >= 0.3 and dt[i] - 0.3 < 2 * V * s.dt
    assert F[i:].max() == 0.
    # work of the tie force = elastic energy + sliding dissipation (to the time step)
    W = sum(0.5 * (np.linalg.norm(a[3]) + np.linalg.norm(b[3])) * (b[2] - a[2]) for a, b in zip(h[:-1], h[1:]))
    assert h[-1][5] == pytest.approx(W, rel=1e-3)


def test_normal_isym_and_quadratic():
    r"""Rupture in tension at ``Max_N_Dist`` with the force never above the stress limit times the
    area.

    In compression with ``Isym`` = 1 the force is `K \delta` (1e-6), not limited, and the tie does
    not break. With the quadratic criterion a diagonal motion breaks the tie before either distance
    reaches its own limit."""
    # tension: limited and broken at Max_N_Dist
    s, tie, h = run([0., 0., 1.], dn_max=0.25, dt_max=1e20)
    dn = np.array([x[1] for x in h])
    on = np.array([x[4] for x in h])
    assert dn[np.argmin(on)] >= 0.25 and not on[-1]
    F = np.array([abs(x[3][2]) for x in h])
    assert F[on].max() <= SMAX * A * (1 + 1e-12)
    # compression with Isym 1: neither limited nor broken
    s, tie, h = run([0., 0., -0.5], dn_max=0.1, dt_max=1e20, isym=1, T=0.5)
    assert all(x[4] for x in h)
    assert abs(h[-1][3][2]) == pytest.approx(K * 0.25, rel=1e-6)
    # quadratic criterion: diagonal motion breaks before either distance alone
    s, tie, h = run([0.6, 0., 0.8], rupt=1, dn_max=0.3, dt_max=0.3, smax=10.)
    on = np.array([x[4] for x in h])
    i = np.argmin(on)
    dn, dt = h[i][1], h[i][2]
    assert (dn / 0.3) ** 2 + (dt / 0.3) ** 2 >= 1. and max(dn, dt) < 0.3


def test_reader(tmp_path):
    r"""The rupture card of a lap-joint deck gives a ``TiedType2Rupture`` with the limits, flags and
    stress curves of the card.

    The areas of the secondary nodes sum to 60 mm^2 and the stiffness is `E t` times
    ``TYPE2_RUPTURE_STFAC``."""
    import or_type2_rupture as ot
    from crashproof.explicit.from_radioss import TYPE2_RUPTURE_STFAC, model_from_radioss
    ot.decks(str(tmp_path))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m = model_from_radioss(str(tmp_path / 'r21q' / 'R21Q_0000.rad'), str(tmp_path / 'r21q' / 'R21Q_0001.rad'),
                               strict=False)
    tie = m.radioss.ties[1]
    assert isinstance(tie, TiedType2Rupture) and tie in m.blocks
    assert (tie.rupt, tie.dn_max, tie.dt_max, tie.isym, tie.ifiltr) == (1, 0.3, 0.3, 0, 0)
    assert tie.sn[1].tolist() == [0.1, 0.1] and tie.sr is None
    s = CrashSolver(m)
    assert float(tie.A.sum()) == pytest.approx(60.)            # quarter areas of the shells
    assert float(tie.k[0]) == pytest.approx(TYPE2_RUPTURE_STFAC * 210.)   # E t of both sides


def test_lap_joint_energy_balance(tmp_path):
    r"""Energy balance of the OpenRadioss TYPE2-rupture lap joint (r21, to 0.6 ms): the tie books
    exactly the work of its forces (1e-12 relative).

    Released elastic energy and sliding are included in ``eint``. The 2-5 % gap of the comparison
    runs is the end-of-increment integration of the elastic membrane hourglass work
    (``hg_energy='radioss'``, the reader's default, as OpenRadioss reports it), which grows once the
    rupture sets the plates ringing. With ``hg_energy='trapezoid'`` the same motion closes the
    balance within 0.5 %."""
    import or_type2_rupture as ot
    from crashproof.explicit.from_radioss import model_from_radioss
    ot.decks(str(tmp_path))
    out = {}
    for hg in ('radioss', 'trapezoid'):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            m = model_from_radioss(str(tmp_path / 'r21' / 'R21_0000.rad'), str(tmp_path / 'r21' / 'R21_0001.rad'),
                                   strict=False, hg_energy=hg)
        m.T = 0.6
        tie = m.radioss.ties[1]
        orig = tie.forces
        cap = {}

        def wrap(sv, dt, orig=orig):
            f0 = sv.fint.clone()
            orig(sv, dt)
            cap['f'] = sv.fint - f0
        tie.forces = wrap
        s = CrashSolver(m)
        f_old, u_old, W = torch.zeros_like(s.u), s.u.clone(), 0.
        while s.t < m.T * (1 - 1e-12):
            s.step()
            W += float((0.5 * (f_old + cap['f']) * (s.u - u_old)).sum())
            f_old, u_old = cap['f'], s.u.clone()
        E = s.E
        assert not bool(tie.active.any())                       # all ties broke
        assert float(tie.eint.sum()) == pytest.approx(W, rel=1e-12)
        out[hg] = (abs(E['ALLWK'] - E['ALLIE'] - E['ALLKE']) / E['ALLWK'], s.u)
    assert torch.equal(out['radioss'][1], out['trapezoid'][1])
    assert out['radioss'][0] > 0.015 and out['trapezoid'][0] < 0.005
