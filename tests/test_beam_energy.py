r"""Energy and forces of undamped elastic beams that turn and vibrate over many increments.

The references are properties of the exact motion: a free element that spins about its axis keeps the amplitude of its
bending moment, the axial force is `E A \ln(L/L_0)` whatever the path, and the energy of a frame is constant. The
energies are computed here from the velocities, the nodal forces and the section forces, not from the
sums of the solver. Units kg, mm, ms (kN, GPa, J).
"""
import cmath
import math
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_fused_line as fl  # noqa: E402
from crashproof.explicit.model import CrashModel  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402

E, L0 = fl.E, 50.
BLOCKS = {
    'beam': fl.beam(df=1e-30),
    'beam_inertia': fl.beam(df=1e-30, rotary_inertia='section'),
    'beam_axes': fl.beam(df=1e-30, rotary_inertia='section', shear_axes='section'),
    'fibre': fl.fibre(),
    'fibre_axes': fl.fibre(shear_axes='section', shear='elastic', scf=0.25),
    'quadratic': lambda c: fl.QuadraticBeam(np.c_[c[:, 0], [2], c[:, 1]], fl.box(), E, fl.NU, fl.RHO),
}


def _free(kind, v0, w0, f, fused=False):
    r"""Solver of one free element of 50 mm along ``x``; the middle node of the quadratic beam has the mean motion"""
    n = 3 if kind == 'quadratic' else 2
    X = np.array([[0., 0, 0], [L0, 0, 0], [L0 / 2, 0, 0]])[:n]
    v0, w0 = (np.vstack((a, np.mean(a, 0)))[:n] for a in (np.asarray(v0, float), np.asarray(w0, float)))
    m = CrashModel(X0=X, rot=np.ones(n, bool), blocks=[BLOCKS[kind](np.array([[0, 1]]))], v0=v0, w0=w0, T=1e9, dt_factor=f)
    if fused:
        assert fl.fuse_model(m, strict=True) == 1
    return CrashSolver(m)


CASES = [(k, u) for k in BLOCKS for u in (False, True) if not (u and k == 'quadratic')]


@pytest.mark.parametrize('kind, fused', CASES)
def test_bending_of_a_spinning_element(kind, fused):
    r"""Free element that spins about its axis at 5 rad/ms with a small bending vibration: the moment does not grow

    Its amplitude is constant (Notes of ``Beam``, Energy). With the curvature increments on the axes of the start of the increment it grows by the
    factor `|\lambda|` per increment, `\lambda + 1/\lambda = 2\cos(\alpha/2) - \omega^2 \Delta t^2 e^{i\alpha/2}`, `\alpha` the spin per
    increment; the run is long enough for that to be a factor of 5 at least, computed here."""
    spin, p = 5., 1e-3
    s = _free(kind, np.zeros((2, 3)), [[spin, p, 0.], [spin, -p, 0.]], 0.9, fused)
    b = s.model.blocks[0]
    q, dt = getattr(b, 'points', b), s.next_dt()
    # bending with opposite end rotations; the quadratic beam has the same mode with its middle node at rest
    w2, a = 2. * E * float(q.Iyy[0]) / (L0 * float(s.Ir[0])), spin * dt
    c = 2. * math.cos(a / 2) - w2 * dt * dt * cmath.exp(0.5j * a)
    r = cmath.sqrt(c * c - 4.)
    rate = math.log(max(abs(c + r), abs(c - r)) / 2.)
    n = int(math.log(16.) / rate) + 1
    assert n < 8000
    M = []
    for _ in range(n):
        s.step(dt)
        M.append(float(q.M[0, 1:].norm()))
    k = n // 4
    assert max(M[-k:]) == pytest.approx(max(M[:k]), rel=0.02)


@pytest.mark.parametrize('kind, fused', CASES)
def test_axial_force_after_many_oscillations(kind, fused):
    r"""Free bar in axial vibration of 2 % strain: the axial force stays `E A \ln(L/L_0)` over 2000 increments

    The strain increments are `\ln(L^{n+1}/L^n)`, so their sum depends on the length only, to round-off. With the
    increments `\Delta L/L^{n+1}` it is off by `-\tfrac12\sum(\Delta L/L)^2`, always in compression: more than half the largest force in this
    run."""
    c = math.sqrt(E / fl.RHO)
    s = _free(kind, [[-0.02 * c, 0., 0.], [0.02 * c, 0., 0.]], np.zeros((2, 3)), 0.8, fused)
    b = s.model.blocks[0]
    q, A = getattr(b, 'points', b), 25.
    top, old, bias = 0., q.Lold.clone(), 0.
    for _ in range(2000):
        s.step()
        top, bias, old = max(top, float(q.F[0, 0])), bias + 0.5 * float((q.Lold / old - 1.)[0]) ** 2, q.Lold.clone()
    assert top > 0.005 * E * A and bias * E * A > 0.5 * top
    assert q.F[:, 0].numpy() == pytest.approx(E * A * np.log((q.Lold / q.L0).numpy()), abs=1e-10 * top)


def _energy(s):
    r"""Kinetic energy at the time of the forces and elastic energy of the section forces"""
    b, dt = s.model.blocks[0], s.dt_prev
    n = lambda x: x.numpy()
    m, I, on = n(s.mass)[:, None], n(s.Ir)[:, None], ~n(s.presc)[:, :1].astype(bool)
    ke = 0.5 * (on * (m * (n(s.v) - 0.5 * dt * n(s.fint) / m) ** 2 + I * (n(s.w) - 0.5 * dt * n(s.mint) / I) ** 2)).sum()
    F, M, (Sz, Sy) = n(b.F), n(b.M), (n(x) for x in b._shear_yz(b.Lold))
    u = F[:, 0] ** 2 / (E * n(b.A)) + F[:, 1] ** 2 / Sz + F[:, 2] ** 2 / Sy
    u = u + M[:, 0] ** 2 / (b.G * n(b.Ixx)) + (M[:, 1] ** 2 / n(b.Iyy) + M[:, 2] ** 2 / n(b.Izz)) / E
    return ke, 0.5 * (n(b.Lold) * u).sum()


@pytest.mark.parametrize('kind, fused', [('fibre', False), ('fibre', True), ('fibre_axes', True), ('beam', True)])
def test_energy_of_a_tumbling_frame(kind, fused, monkeypatch):
    r"""Clamped lattice of 32 beams with random velocities of up to 30 m/s, 3000 increments: constant energy

    Mean of kinetic and elastic energy over the last sixth of the run against the first, 1 %: means, because the energy of central
    differences fluctuates by a few percent at 0.9 of the stable increment. Before the increments were taken at mid-increment they
    gained 31 % (``fibre``), 37 % (``fibre_axes``) and 10 % (``beam``)."""
    monkeypatch.setitem(fl.CASES, 'energy', BLOCKS[kind])
    m = fl.model('energy', speed=30.)
    m.dt_factor = 0.9
    if fused:
        assert fl.fuse_model(m, strict=True) == 1
    s, e = CrashSolver(m), []
    for _ in range(3000):
        s.step()
        e.append(sum(_energy(s)))
    assert np.mean(e[-500:]) == pytest.approx(np.mean(e[:500]), rel=0.01)
    assert s.E['ALLKE'] + s.E['ALLIE'] == pytest.approx(e[-1], rel=0.02)
