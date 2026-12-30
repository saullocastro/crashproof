r"""Linear bulk viscosity of beams and trusses (``crashproof.explicit.line_viscosity``): against single elements of Abaqus/Explicit, compiled
against torch, energy balance, decay, stability, restart, mass scaling, and what the reader of Abaqus decks makes of ``*BULK VISCOSITY``"""
import importlib.util
import json
import math
import os
import types

import numpy as np
import pytest
import torch

import test_fused_line as lattice
from crashproof.explicit.beam import Beam
from crashproof.explicit.beam_sections import abaqus_section
from crashproof.explicit.fibre_beam import FibreBeam
from crashproof.explicit.fused_shell import fuse_model
from crashproof.explicit.line_viscosity import set_line_viscosity, product_factor
from crashproof.explicit.model import CrashModel
from crashproof.explicit.plane_stress import JohnsonCookHardening
from crashproof.explicit.quadratic_beam import QuadraticBeam
from crashproof.explicit.restart import load_restart, save_restart
from crashproof.explicit.shell_viscosity import scale_mass
from crashproof.explicit.solver import CrashSolver
from crashproof.explicit.truss import Truss

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def script(name):
    r"""Module of a script of ``verif/crash/line_viscosity``; there is another ``single.py`` for shells"""
    spec = importlib.util.spec_from_file_location('line_' + name, os.path.join(ROOT, 'verif', 'crash', 'line_viscosity', name + '.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


single, frame = script('single'), script('frame')

E, NU, RHO = 210., .3, 7.8e-6
#: largest relative difference of the viscous power by group; not here: what is documented as different (plastic flow, PIPE31)
LIMITS = {'axial and bending': 1.5e-4, 'shear and torsion': 1e-9, 'rectangle': 0.015, 'after a stretch': 0.065}
angle = lambda: abaqus_section('L', (3., 4., .3, .5))
#: without ``df``: ``Beam`` takes 0.01 for 0, as Radioss,  and whose work is not in ``eint``
KINDS = {
    'truss': lambda c, **k: Truss(c, 3., E, NU, RHO, area='incompressible', **k),
    'beam': lambda c, **k: Beam(c, 3., 2., 1., 1.5, E, NU, RHO, df=1e-30, shear_factors=(.85, .8), rotary_inertia='section', **k),
    'beam_scaled': lambda c, **k: Beam(c, 3., 2., 1., 1.5, E, NU, RHO, df=1e-30, **k),
    'beam_axes': lambda c, **k: Beam(c, 3., 2., 1., 1.5, E, NU, RHO, df=1e-30, shear_factors=(.85, .8), scf=.25, shear_axes='section', rotary_inertia='section', **k),
    'fibre': lambda c, **k: FibreBeam(c, abaqus_section('CIRC', (1.,)), E, NU, RHO, rotary_inertia='section', shear='elastic', scf=.25, **k),
    'fibre_offset': lambda c, **k: FibreBeam(c, angle(), E, NU, RHO, rotary_inertia='section', shear='elastic', scf=.25, shear_axes='section', **k),
}


def bar(kind, n=12, h=10., b1=0.06, speed=.02, seed=3, compiled=False):
    r"""A free chain of ``n`` elements along x with small random velocities; trusses move along x only"""
    X = np.zeros((n + 1, 3))
    X[:, 0] = h * np.arange(n + 1)
    c = np.c_[np.arange(n), np.arange(1, n + 1)]
    if kind == 'quadratic':
        b = QuadraticBeam(np.c_[c[::2, 0], c[1::2]], angle(), E, NU, RHO)
    else:
        b = KINDS[kind](c)
    v = np.random.default_rng(seed).uniform(-speed, speed, X.shape)
    if kind == 'truss':
        v[:, 1:] = 0.
    m = CrashModel(X0=X, rot=None if kind == 'truss' else np.ones(n + 1, bool), blocks=[b], v0=v, T=1e3)
    assert set_line_viscosity(m, b1) == 1
    if compiled:
        assert fuse_model(m, strict=True) == 1
    return m


# ------------------------------------------------------------------------------------------------------ against Abaqus
@pytest.mark.parametrize('compiled', [False, True])
def test_powers_of_single_elements_of_abaqus(compiled):
    r"""Viscous power of the measured elements, with the blocks that the reader makes of them. B32 has no compiled version"""
    with open(single.MEASURED) as f:
        cases = [c for c in json.load(f) if c['kind'] != 'PIPE31' and not c.get('pl') and not (compiled and c['kind'] == 'B32')]
    got = single.compare(cases, compiled)
    assert sum(q[3] for q in got.values()) > (170 if compiled else 200)
    for (kind, group), (d, *_) in got.items():
        assert d < LIMITS[group], (kind, group, d)


def test_time_step_factor_is_that_of_abaqus():
    r"""Stable increment with the viscosity over that without: `\sqrt{1 + b_1^2} - b_1` where the axial mode governs, in Abaqus and here"""
    f = lambda b: math.sqrt(1. + b * b) - b
    with open(single.MEASURED) as g:
        q = [c for c in json.load(g) if c['kind'] in ('T3D2', 'B31') and 'edt' in c and abs(c['rate']) < 1. and 'scale' not in c]
    seen = 0
    for c in q:
        if c['b'] == 0.:
            other = [d for d in q if d['b'] > 0. and all(d.get(k) == c.get(k) for k in ('kind', 'sec', 'mode', 'L', 'nu', 'E', 'rho', 'rate', 'ctl'))]
            for d in other:
                b = d['b'] * (.5 if d.get('ctl') and d['kind'] == 'T3D2' else 1.)
                assert d['edt'] / c['edt'] == pytest.approx(f(b), rel=2e-3), (c, d)
                seen += 1
    assert seen > 100
    for kind in ('truss', 'beam_scaled'):
        dt = [CrashSolver(bar(kind, b1=b)).model.blocks[0].stable_dt() for b in (0., .06, .12)]
        assert all(torch.allclose(d, dt[0] * f(b), rtol=1e-12) for d, b in zip(dt[1:], (.06, .12)))


def test_frame_that_vibrates_against_abaqus():
    r"""A free frame of B31: energy left and viscous energy of Abaqus within 0.025 of the start energy, at 20 ms within 0.002"""
    with open(os.path.join(frame.HERE, 'frame.json')) as f:
        ref = json.load(f)['0.06']
    got = frame.run(.06)[0]
    d = np.abs(np.array(got)[:, 1:] - np.array(ref)[:, 1:])
    assert d.max() < 0.025 and d[-1].max() < 0.002 and got[-1][2] > 0.8


# --------------------------------------------------------------------------------------------------- compiled and restart
VISCOUS = ('evd', '_qbv', '_kbv')
#: largest difference where it is not 1e-8; two torch runs of ``t_rate`` whose start velocities differ in the last bit are 4e-8 apart
TOL = dict(lattice.TOL, t_rate=1e-7)


def lattice_run(name, n, compiled, device='cpu', start=None):
    m = lattice.model(name)
    assert set_line_viscosity(m, .12) == 1
    if compiled:
        assert fuse_model(m, strict=True) == 1
    s = CrashSolver(m, device=device)
    if start:
        load_restart(s, start)
    for _ in range(n):
        s.step()
    b = m.blocks[0]
    return s, {**lattice.state(s), **{k: getattr(b, k).detach().cpu().clone() for k in VISCOUS}}


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=lattice.cuda)])
@pytest.mark.parametrize('name', [k for k in lattice.CASES if k[0] in 'tbf'])
def test_compiled_equals_torch(name, device):
    r"""The lattices of ``test_fused_line`` with the viscosity: gaps, yield, rates, heat, failure, released ends, offset sections"""
    n = 60 if name in lattice.SHORT else 150
    s, a = lattice_run(name, n, True, device)
    lattice.close(lattice_run(name, n, False, device)[1], a, TOL.get(name, 1e-8))
    assert float(a['evd'].sum()) > 0.
    x, y = [CrashSolver(m).model.blocks[0] for m in (lattice.model(name), s.model)]
    assert float((y.stable_dt() / x.stable_dt()).max()) <= 1. + 1e-12


@pytest.mark.parametrize('name', ['t_heat', 'b_rel', 'b_sec_b31', 'f_sec_open'])
def test_restart(name, tmp_path):
    r"""Continued from a file: the same bits as without the interruption, the viscous forces of the last increment included"""
    for compiled in (False, True):
        a = lattice_run(name, 60, compiled)[1]
        save_restart(lattice_run(name, 30, compiled)[0], str(tmp_path / 'a.rst'))
        lattice.close(a, lattice_run(name, 30, compiled, start=str(tmp_path / 'a.rst'))[1], 0.)


# -------------------------------------------------------------------------------------------------- energy, stability
@pytest.mark.parametrize('kind', sorted(KINDS) + ['quadratic'])
def test_energy_balance(kind):
    r"""A free elastic chain with equal increments keeps `v_{n-1/2} M v_{n+1/2} / 2 + E_n`, the energy that central differences conserve; ``evd`` is
    part of `E_n` and takes a good share of it, the momentum stays. Without the viscosity ``evd`` is zero"""
    m = bar(kind)
    s, b = CrashSolver(m), m.blocks[0]
    p0, dt, total = (s.mass[:, None] * s.v).sum(0), 0.8 * s.next_dt(), []
    for i in range(300):
        v, w, e = s.v.clone(), s.w.clone(), float(b.eint.sum())
        s.step(dt)
        total.append(e + 0.5 * float((s.mass[:, None] * v * s.v).sum() + (s.Ir[:, None] * w * s.w).sum()))
    assert np.ptp(total[2:]) < 2e-5 * total[2]
    assert float(b.evd.sum()) > 0.15 * total[2]
    assert float(((s.mass[:, None] * s.v).sum(0) - p0).abs().max()) < 1e-10 * float(s.mass.sum()) * 0.02
    s0 = CrashSolver(bar(kind, b1=0.))
    for _ in range(20):
        s0.step()
    assert float(s0.model.blocks[0].evd.abs().sum()) == 0. and s0.model.blocks[0]._kbv is None


def test_decay_of_a_wave():
    r"""The fourth longitudinal mode of a free bar loses its energy at the rate `b_1 L k \omega`; truss, beam and fibre beam"""
    n, h = 80, 10.
    k = 4. * np.pi / (n * h)
    omega = k * math.sqrt(E / RHO)
    for kind in ('truss', 'beam', 'fibre'):
        m = bar(kind, n, h, speed=0.)
        m.v0 = np.outer(np.cos(k * m.X0[:, 0]), (1e-3, 0., 0.))
        m.T = 10. * 2. * np.pi / omega
        s = CrashSolver(m)
        e0 = s.E['ALLKE']
        while s.t < m.T * (1. - 1e-9):
            s.step()
        left = (s.E['ALLKE'] + s.E['ALLIE'] - float(m.blocks[0].evd.sum())) / e0
        assert left == pytest.approx(math.exp(-0.06 * h * k * omega * m.T), rel=0.02), kind


@pytest.mark.parametrize('stretch', [0.8, 1., 1.3])
@pytest.mark.parametrize('kind', sorted(KINDS) + ['quadratic'])
def test_stable_time_step(kind, stretch):
    r"""One free element: with ``x' = v`` at the half steps and the viscous force of the last half step, the amplification matrix of the
    increment 0.9 dt has no eigenvalue above 1, with a coefficient up to four times the default one"""
    if (kind, stretch) == ('beam_scaled', 1.3):
        pytest.skip('L / c of the inertia of Radioss is too long for a free beam stretched by more than 23 %, with or without viscosity')
    T = lambda a: torch.as_tensor(np.array(a, float))
    trace = []
    for b1 in (0., .06, .24):
        m = bar(kind, 2 if kind == 'quadratic' else 1, b1=b1)
        b, X = m.blocks[0], m.X0
        n, q = len(X), 3 if kind == 'truss' else 6
        X1 = T(np.c_[X[:, 0] * (stretch - 1.), 0. * X[:, 1:]])

        def force(u, h):                                       # change of the force after one increment h with the velocity u / h
            s = types.SimpleNamespace(dev=torch.device('cpu'), dtype=torch.float64, nn=n, X0=T(X), u=X1, w=T(0. * X), v=T(0. * X),
                                      rot=torch.ones(n, dtype=torch.bool), fint=torch.zeros(n, 3, dtype=torch.float64), mint=torch.zeros(n, 3, dtype=torch.float64))
            b.setup(s)
            b.forces(s, 1e30)                                  # stretch without viscous force
            for k in ('F', 'M', 'stress', 'sigf', 'Fel', 'Mel'):   # no stress: its geometric stiffness is not in the bound
                for o in (b, getattr(b, 'points', b)):
                    if hasattr(o, k):
                        getattr(o, k).zero_()
            for o in (b, getattr(b, 'points', b)):
                if getattr(o, '_qbv', None) is not None:
                    o._qbv = 0. * o._qbv
            step = float(b.stable_dt_current(s)[0])
            s.u, s.w = X1 + T(u[:, :3]), T(u[:, 3:] / h)
            s.fint, s.mint = 0. * s.fint, 0. * s.mint
            b.forces(s, h)
            return torch.cat((s.fint, s.mint), 1)[:, :q].numpy().ravel(), step
        d = 1e-6
        unit = [np.pad(np.eye(q * n)[i].reshape(n, q), ((0, 0), (0, 6 - q))) * d for i in range(q * n)]
        K = np.array([force(u, 1e6)[0] for u in unit]).T / d   # the stiffness: the viscosity goes with 1 / h
        C = (np.array([force(u, 1e-3)[0] for u in unit]).T / d - K) * 1e-3
        ma, ir = (x.numpy() for x in b.masses(torch.ones(1, dtype=torch.float64)))
        im = 1. / np.stack((ma, ma, ma, ir, ir, ir)[:q], 1).ravel()
        h = 0.9 * force(unit[0], 1.)[1]
        K, C, one = im[:, None] * K, im[:, None] * C, np.eye(q * n)
        G = np.block([[one - h * C, -h * K], [h * (one - h * C), one - h * h * K]])
        assert np.abs(np.linalg.eigvals(G)).max() < 1. + 2e-4, (b1, np.abs(np.linalg.eigvals(G)).max())
        trace.append(np.trace(C))
    assert trace[1] > 0. and trace[2] - trace[0] == pytest.approx(4. * (trace[1] - trace[0]), rel=1e-4)


def test_rigid_motion_gives_no_viscous_force():
    r"""A chain that turns at constant speed. What is left comes from the finite angle of an increment and falls with the square of the speed"""
    for kind in sorted(KINDS) + ['quadratic']:
        share = []
        for f in (1., .1):
            m = bar(kind, speed=0.)
            w = f * np.array([3., 2., 1.])
            m.v0 = np.cross(w, m.X0 - m.X0.mean(0))
            m.w0 = None if kind == 'truss' else np.tile(w, (len(m.X0), 1))
            s = CrashSolver(m)
            for _ in range(200):
                s.step()
            share.append(abs(float(m.blocks[0].evd.sum())) / s.E['ALLKE'])
        assert share[0] < 2e-4 and share[1] < 2e-6, (kind, share)


# --------------------------------------------------------------------------------------------------------- the rest
@pytest.mark.parametrize('kind', ['truss', 'fibre_offset', 'quadratic'])
def test_mass_scaling_scales_the_viscosity(kind):
    r"""Four times the mass, twice the viscosity, for the points of a quadratic beam too, and the same factor of the time step"""
    m = bar(kind)
    b = CrashSolver(m).model.blocks[0]
    o = getattr(b, 'points', b)
    k = o._kbv.clone()
    scale_mass(b, torch.full((b.ne,), 4., dtype=torch.float64))
    assert torch.allclose(o._kbv, 2. * k, rtol=1e-14)


def test_plastic_beam_and_section_forces():
    r"""``F`` and ``M`` do not have the viscous forces: a bar pulled at a constant rate has the same ones with and without the viscosity"""
    out = []
    for b1 in (0., .12):
        b = FibreBeam(np.array([[0, 1]]), angle(), E, NU, RHO, hardening=JohnsonCookHardening(.3, .5, .4))
        b.b_lin = b1
        s = types.SimpleNamespace(dev=torch.device('cpu'), dtype=torch.float64, nn=2, X0=torch.tensor([[0., 0, 0], [10, 0, 0]], dtype=torch.float64),
                                  rot=torch.ones(2, dtype=torch.bool), w=torch.zeros(2, 3, dtype=torch.float64))
        s.u, s.fint, s.mint = 0. * s.X0, 0. * s.X0, 0. * s.X0
        b.setup(s)
        for _ in range(20):
            s.u = s.u + torch.tensor([[0., 0, 0], [.01, 0, 0]], dtype=torch.float64)
            s.fint = 0. * s.fint
            b.forces(s, 1e-3)
        out.append((b.F.clone(), b.M.clone(), float(s.fint[1, 0]), float(b.eint.sum() - b.evd.sum())))
    assert torch.equal(out[0][0], out[1][0]) and torch.equal(out[0][1], out[1][1])
    assert out[1][2] > 1.05 * out[0][2] and out[0][3] == pytest.approx(out[1][3], rel=1e-12)


def test_errors():
    m = bar('truss')
    for b1 in (-1., math.inf):
        with pytest.raises(ValueError, match='b1 must be'):
            set_line_viscosity(m, b1)
    with pytest.raises(ValueError, match='not a Truss'):
        set_line_viscosity(m, .06, blocks=[object()])
    assert Truss.b_lin == Beam.b_lin == FibreBeam.b_lin == QuadraticBeam.b_lin == 0.


DECK = """*HEADING
*NODE, NSET=ALL
1, 0., 0., 0.
2, 10., 0., 0.
3, 20., 0., 0.
4, 30., 0., 0.
5, 40., 0., 0.
6, 50., 0., 0.
*ELEMENT, TYPE=T3D2, ELSET=A
1, 1, 2
*ELEMENT, TYPE=B31, ELSET=B
2, 2, 3
*ELEMENT, TYPE=B31, ELSET=C
3, 3, 4
*ELEMENT, TYPE=B32, ELSET=D
4, 4, 5, 6
*SECTION CONTROLS, NAME=HALF
, , , 0.5, 0.
*SOLID SECTION, ELSET=A, MATERIAL=M, CONTROLS=HALF
3.
*BEAM SECTION, ELSET=B, MATERIAL=M, SECTION=CIRC, CONTROLS=HALF
1.
0., 0., -1.
*BEAM GENERAL SECTION, ELSET=C, SECTION=GENERAL, DENSITY=7.8e-6
3., 2., 0., 1., 1.5
0., 0., -1.
210., 80.
*BEAM SECTION, ELSET=D, MATERIAL=M, SECTION=CIRC
1.
0., 0., -1.
*MATERIAL, NAME=M
*DENSITY
7.8e-6
*ELASTIC
210., 0.3
*STEP, NLGEOM=YES
*DYNAMIC, EXPLICIT
, 1e-3
%s*END STEP
"""


@pytest.mark.parametrize('step, b1', [('', .06), ('*BULK VISCOSITY\n0.1, 1.\n', .1), ('*BULK VISCOSITY\n0., 0.\n', 0.)])
def test_reader(step, b1, tmp_path):
    r"""The coefficient of the deck, 0.06 without the keyword. The factor of the section controls holds for a truss and not for a beam, as measured"""
    from crashproof.explicit.from_abaqus import model_from_abaqus
    p = tmp_path / 'a.inp'
    p.write_text(DECK % step)
    m = model_from_abaqus(str(p))
    got = [(type(b).__name__, b.b_lin) for b in m.blocks if hasattr(b, 'bv_line')]
    assert sorted(k for k, _ in got) == ['Beam', 'FibreBeam', 'QuadraticBeam', 'Truss']
    assert all(b == pytest.approx(b1 * (.5 if k == 'Truss' else 1.)) for k, b in got)
    text = ' '.join(r['message'] for r in m.abaqus.report_all())
    assert 'beams (axial and bending) and trusses' in text and 'without effect on beams' in text
    s = CrashSolver(m)
    s.step()
    assert all((b._kbv is not None) == (b1 > 0.) for b in m.blocks if hasattr(b, 'bv_line'))


def test_bound_of_the_product_of_inertia():
    r"""The viscous section matrix has no product of inertia about the centroid; its largest eigenvalue against that of the stiffness stays below the
    factor of the time step, for random sections and any ratio of the scales of force and moment"""
    r, worst = np.random.default_rng(1), 0.
    for _ in range(4000):
        A, (yc, zc) = 1., r.normal(size=2) * 10. ** r.uniform(-1., 1.)
        iy, iz = 10. ** r.uniform(-2., 1., 2)
        iyz = r.uniform(-1., 1.) * math.sqrt(iy * iz)
        s = types.SimpleNamespace(area=A, yc=yc, zc=zc, Iyy=iy + A * zc ** 2, Izz=iz + A * yc ** 2, Iyz=iyz + A * yc * zc)
        V = np.array([[A, A * zc, -A * yc], [A * zc, s.Iyy, -A * yc * zc], [-A * yc, -A * yc * zc, s.Izz]])
        K = V.copy()
        K[1, 2] = K[2, 1] = -s.Iyz
        p = np.diag([1.] + [10. ** r.uniform(-1.5, 1.5)] * 2)
        ratio = np.linalg.eigvalsh(p @ V @ p)[-1] / np.linalg.eigvalsh(p @ K @ p)[-1]
        assert ratio <= product_factor(s) * (1. + 1e-12)
        worst = max(worst, ratio)
    assert worst > 1.05                                        # the factor is needed
