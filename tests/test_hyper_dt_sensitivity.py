r"""Time-step sensitivity of the Mooney-Rivlin Tet4 cantilever (``tcant_mr`` of
``verif/crash/fused/check_solid.py``): what the 4.4e-5 of the torch-against-torch check is.

Two runs whose initial coordinates differ by a factor 1 + 1e-15 have time steps that differ by
up to 4.6e-5 (from increment 7 on) and displacements that differ by 1.3e-11 after the 2950
increments of the case. The time step tracks the effective shear modulus of the increment,
`2\hat\mu = \Delta\boldsymbol s:\Delta\boldsymbol e / \Delta\boldsymbol e:\Delta\boldsymbol e`
(:meth:`~crashproof.explicit.hyperelastic.PolynomialHyperelastic._track`), a ratio of
differences that amplifies round-off where the deviatoric increment is small; without it (the
shear part of the time-step modulus from `\mu_0`) the time steps agree to 6e-12 and the
displacements to 4e-14. The sensitivity is that of the time step alone, the response follows
it at round-off level; `\hat\mu` is kept, as it keeps the time step conservative when the
rubber stiffens in shear (runs in ``~/work/runs_cp_followups4/t5``, cp_followups4 report).
"""
import os
import sys

import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'verif', 'crash', 'fused'))


@pytest.fixture(autouse=True)
def _f64():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def _run(perturb, t_end, frozen_mu=False, monkeypatch=None):
    r"""Time steps and displacements at ``t_end`` (the same time in both runs: the last increment
    is shortened; at a fixed increment count the runs are at different times)"""
    import check_solid as cs
    from crashproof.explicit.solver import CrashSolver
    m = cs.case_tcant('mr', T=2e-3, v=500.)(False)
    m.T = t_end                             # the loading keeps the amplitude of T = 2e-3
    if perturb:
        m.X0 = m.X0 * (1. + 1e-15)
    if frozen_mu:
        mat = m.blocks[0].material
        monkeypatch.setattr(mat, 'wave_modulus_points',
                            lambda sv: torch.clamp(sv[:, 0], min=mat.wave_modulus), raising=False)
    s = CrashSolver(m)
    dts = []
    while s.t < m.T * (1 - 1e-12):
        s.step()
        dts.append(float(s.dt_prev))
    return np.array(dts), s.u.clone()


def test_tcant_mr_dt_sensitivity_from_tracked_shear_modulus(monkeypatch):
    r"""A 1e-15 change of the coordinates changes the time step, but hardly the displacements

    About 150 increments: the time steps differ by more than 1e-8 and the displacements by less than
    1e-9 (relative). Without the tracked shear modulus the time steps agree to 1e-10, so the
    sensitivity comes from it. The bounds are wider than the values in the module docstring."""
    t_end = 1e-4                            # about 150 increments
    d0, u0 = _run(False, t_end)
    d1, u1 = _run(True, t_end)
    k = min(len(d0), len(d1)) - 1           # the last (shortened) increments excluded
    rel_dt = np.abs(d1[:k] / d0[:k] - 1.).max()
    rel_u = float((u1 - u0).abs().max()) / float(u0.abs().max())
    assert rel_dt > 1e-8                    # the time step follows the round-off of mu-hat
    assert rel_u < 1e-9                     # the response does not
    f0, _ = _run(False, t_end, True, monkeypatch)
    f1, _ = _run(True, t_end, True, monkeypatch)
    k = min(len(f0), len(f1)) - 1
    assert np.abs(f1[:k] / f0[:k] - 1.).max() < 1e-10
