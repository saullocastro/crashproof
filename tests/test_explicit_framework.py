"""The central-difference framework of :mod:`crashproof.explicit.solver` with a minimal spring block.

A mass on a linear spring (node 0 fixed, node 1 free with mass m, stiffness k, initial velocity v0)
oscillates with the period 2 pi sqrt(m/k) and amplitude v0 sqrt(m/k) (closed form); the energy
ALLKE + ALLIE stays equal to the initial kinetic energy (no external work: the fixed node does not
move). Central differences have a period error of order (omega dt)^2 / 24, so with omega dt = 0.05
the displacement after one period agrees with the closed form to ~1e-3 of the amplitude, and the
energy balance (kinetic energy at the averaged velocity) to ~1e-3.
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from crashproof.explicit.model import CrashModel, Prescribed  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402


class Spring:
    """Linear spring between node pairs; test helper with the block interface"""

    def __init__(self, conn, k, m_node, dt_elem):
        self.conn, self.k, self.m_node, self.dt_elem = np.asarray(conn), k, m_node, dt_elem

    def setup(self, s):
        self.c = torch.as_tensor(self.conn, device=s.dev)
        self.eint = torch.zeros(len(self.conn), dtype=s.dtype, device=s.dev)
        self.nn, self.dev, self.dtype = s.nn, s.dev, s.dtype

    def masses(self, scale):
        m = torch.zeros(self.nn, dtype=self.dtype, device=self.dev)
        m.index_add_(0, self.c.flatten(), torch.full((self.c.numel(),), self.m_node, dtype=self.dtype))
        return m, torch.zeros_like(m)

    def stable_dt(self):
        return torch.full((len(self.conn),), self.dt_elem, dtype=self.dtype)

    def forces(self, s, dt):
        d = s.u[self.c[:, 1]] - s.u[self.c[:, 0]]
        f = self.k * d
        s.fint.index_add_(0, self.c[:, 1], f)
        s.fint.index_add_(0, self.c[:, 0], -f)
        self.eint = 0.5 * self.k * (d ** 2).sum(1)


def test_spring_mass_period_and_energy():
    r"""Mass on a linear spring over one period against ``x = (v0/omega) sin(omega t)``.

    The errors are those of the central differences: the frequency is too high by `(\omega dt)^2 / 24`, which
    gives the displacement error `(\omega dt)^2 \omega T / 24` of the amplitude, and ``ALLKE + ALLIE`` of the first
    increment on oscillates by `(\omega dt)^2 / 4` (both with 5 % for the higher orders at omega dt = 0.05)."""
    m, k, v0 = 2.0, 50.0, 1.0
    om = np.sqrt(k / m)
    dt = 0.05 / om
    X0 = np.array([[0., 0., 0.], [1., 0., 0.]])
    v = np.zeros((2, 3)); v[1, 0] = v0
    model = CrashModel(X0=X0, blocks=[Spring([[0, 1]], k, m, dt / 0.9)], v0=v,
                       prescribed=[Prescribed(nodes=np.array([0]), dofs=(0, 1, 2))], T=2 * np.pi / om)
    s = CrashSolver(model)
    assert abs(s.dt - dt) < 1e-15
    ke0 = 0.5 * m * v0 ** 2
    err = []
    while s.t < model.T * (1 - 1e-12):
        s.step()
        err.append(abs(s.E['ALLKE'] + s.E['ALLIE'] - ke0) / ke0)
    amp = v0 / om
    x_exact = amp * np.sin(om * s.t)
    assert abs(float(s.u[1, 0]) - x_exact) < 1.05 * 0.05 ** 2 * 2 * np.pi / 24 * amp
    assert max(err[1:]) < 1.05 * 0.05 ** 2 / 4


def test_constant_force_on_free_mass():
    """A constant force F on a free node of mass m (a zero-stiffness spring gives the mass) gives
    u = F t^2 / (2 m) exactly with central differences from rest when the initial acceleration
    is taken from the load at t = 0, and ALLWK = ALLKE to round-off (no internal energy)."""
    from crashproof.explicit.model import Load
    m, F = 3.0, 2.0
    X0 = np.array([[0., 0., 0.], [1., 0., 0.]])
    model = CrashModel(X0=X0, blocks=[Spring([[0, 1]], 0.0, m, 1e-2 / 0.9)],
                       loads=[Load(nodes=np.array([1]), dof=0, value=F)],
                       prescribed=[Prescribed(nodes=np.array([0]), dofs=(0, 1, 2))], T=1.0)
    s = CrashSolver(model)
    s.run()
    assert abs(float(s.u[1, 0]) - F * s.t ** 2 / (2 * m)) < 1e-12
    assert abs(s.E['ALLWK'] - s.E['ALLKE']) < 1e-12 * s.E['ALLKE']


def test_step_prescribed_velocity_work():
    """A prescribed velocity that starts as a step (constant amplitude from t = 0) on a free mass
    with no stiffness: the work done on it, ALLWK, equals its kinetic energy 1/2 m V^2 (the
    impulse at the jump included) to round-off."""
    m, V = 2.0, 3.0
    X0 = np.array([[0., 0., 0.], [1., 0., 0.]])
    model = CrashModel(X0=X0, blocks=[Spring([[0, 1]], 0.0, m, 1e-2 / 0.9)],
                       prescribed=[Prescribed(nodes=np.array([0]), dofs=(0, 1, 2)),
                                   Prescribed(nodes=np.array([1]), dofs=(0,), kind='velocity', value=V)],
                       T=0.1)
    s = CrashSolver(model)
    s.run()
    assert abs(s.E['ALLWK'] - 0.5 * m * V ** 2) < 1e-12 * m * V ** 2
    assert abs(s.E['ALLKE'] - 0.5 * m * V ** 2) < 1e-12 * m * V ** 2
