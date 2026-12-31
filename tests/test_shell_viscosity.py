r"""Linear bulk viscosity of the shells (``crashproof.explicit.shell_viscosity``): against single elements of Abaqus/Explicit, compiled against
torch, energy balance, stability, restart, and what the reader of Abaqus decks makes of ``*BULK VISCOSITY``"""
import json
import os
import sys
import types

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'verif', 'crash', 'shell_viscosity'))

import single as bv_single  # noqa: E402
from crashproof.explicit.composite import LayeredSection, OrthotropicPlaneStress, Ply  # noqa: E402
from crashproof.explicit.fused_shell import fuse_model  # noqa: E402
from crashproof.explicit.model import CrashModel  # noqa: E402
from crashproof.explicit.plane_stress import ElasticPlaneStress, J2JohnsonCookPlaneStress, JohnsonCookHardening  # noqa: E402
from crashproof.explicit.restart import load_restart, save_restart  # noqa: E402
from crashproof.explicit.shell3 import Shell3  # noqa: E402
from crashproof.explicit.shell4 import Shell4, ShellQEPH  # noqa: E402
from crashproof.explicit.shell4fi import Shell4FI  # noqa: E402
from crashproof.explicit.shell_viscosity import set_shell_viscosity, wave_modulus  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402

E, NU, RHO = 73., .33, 2.78e-6
SHELLS = dict(shell4=Shell4, qeph=ShellQEPH, shell4fi=Shell4FI, shell3=Shell3)
LIMITS = {'membrane': 5e-5, 'bending': 1e-5, 'zero': 1e-9, 'stretched': 1e-3, 'lamina': 8e-3}


def j2(**k):
    return J2JohnsonCookPlaneStress(E, NU, RHO, JohnsonCookHardening(**{**dict(a=.42, b=.683, n=.73, c=0., eps_dot0=1.), **k}))


def layers():
    ply = OrthotropicPlaneStress(130., 9., .3, 5., 1.6e-6, 5., 3.)
    return LayeredSection([Ply(.5, a, ply) for a in (0., 45., -45., 90.)])


def sheet(kind, n=4, wave=2.):
    x, y = np.meshgrid(np.arange(n + 1.) * 10., np.arange(n + 1.) * 9., indexing='ij')
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing='ij')
    a = (i * (n + 1) + j).ravel()
    X = np.stack((x, y, wave * np.sin(x / 9.) * np.cos(y / 8.)), 2).reshape(-1, 3)
    X[:, :2] += np.random.default_rng(3).uniform(-1., 1., (len(X), 2))
    c = np.stack((a, a + n + 1, a + n + 2, a + 1), 1)
    return X, np.concatenate((c[:, [0, 1, 2]], c[:, [0, 2, 3]])) if kind == 'shell3' else c


def model(kind, material=None, b1=0.06, T=1e3, speed=0.5, compiled=False, **k):
    r"""A free sheet with random velocities of its nodes"""
    X, c = sheet(kind)
    if kind in ('qeph', 'shell4fi'):
        k = dict(dict(dn=0.), **k)
    b = SHELLS[kind](c, 2., material or ElasticPlaneStress(E, NU, RHO), N=5, **k)
    m = CrashModel(X0=X, rot=np.ones(len(X), bool), blocks=[b], T=T)
    m.v0 = speed * np.random.default_rng(1).standard_normal(X.shape)
    set_shell_viscosity(m, b1)
    if compiled:
        fuse_model(m, strict=True)
    return m


def run(m, n, device='cpu'):
    s = CrashSolver(m, device=device)
    for _ in range(n):
        s.step()
    return s


# ---------------------------------------------------------------------------------------------------------- Abaqus
@pytest.mark.parametrize('compiled', [False, True])
def test_powers_of_single_elements_of_abaqus(compiled):
    r"""412 cases of S4, S4R, S3R and S3 moved at given rates: shapes, sizes, thickness, material, mass scaling, after a stretch. The in-plane
    bending of an S4 that is no rectangle is not reproduced; the test holds that this is the only group"""
    with open(bv_single.MEASURED) as f:
        cases = json.load(f)
    if compiled:                                               # the elements are those of torch: a part of the cases
        cases = cases[::5]
    out = bv_single.compare(cases, compiled)
    for (kind, block, group), (d, n) in out.items():
        if group in LIMITS:
            assert d < LIMITS[group], (kind, block, group, d)
        else:
            assert kind == 'S4' and group == 'in-plane bending, not rectangular'
    if not compiled:
        assert sum(n for (k, b, g), (d, n) in out.items() if b != 'ShellQEPH') > 350


def test_time_step_factor_is_that_of_abaqus():
    r"""EDT of Abaqus, which contains the factor, over that of its length and wave speed"""
    with open(bv_single.MEASURED) as f:
        cases = [c for c in json.load(f) if 'edt' in c and c['deck'] == 'poisson' and c['shape'] == 'square' and c['mode'] == 'iso']
    assert len(cases) == 20
    for c in cases:
        e, nu, rho = c['mat']
        length = 10. / 2 ** .5 * (0.98 if c['kind'] == 'S4' else 1.)
        b = SHELLS['shell4'](np.arange(4)[None], 1., ElasticPlaneStress(*c['mat']))
        b.b_lin = 0.06
        from crashproof.explicit.shell_viscosity import dt_factor
        assert c['edt'] == pytest.approx(length * (rho / wave_modulus(e, nu)) ** .5 * dt_factor(b), rel=3e-4)


# -------------------------------------------------------------------------------------------------------- compiled
MATERIALS = dict(elastic=lambda: ElasticPlaneStress(E, NU, RHO), j2=j2, breaks=lambda: j2(eps_max=0.02), layers=layers)
SPEED = dict(elastic=.5, layers=.5, j2=40., breaks=40.)                  # 40: yields, and some elements fail
STATE = ('sig', 'thk', 'off', 'eint', 'evd', '_qbv', 'Nres', 'Mres', 'Qres')


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(not torch.cuda.is_available(), reason='no GPU'))])
@pytest.mark.parametrize('mat', sorted(MATERIALS))
@pytest.mark.parametrize('kind', sorted(SHELLS))
def test_compiled_equals_torch(kind, mat, device):
    r"""State, velocities and time steps after 150 increments, with a thickness that changes and elements that fail"""
    if (kind, mat) == ('shell4fi', 'layers'):
        pytest.skip('no compiled version of this section')
    s = [run(model(kind, MATERIALS[mat](), speed=SPEED[mat], compiled=c, ithick=True), 150, device if c else 'cpu') for c in (False, True)]
    a, b = (x.model.blocks[0] for x in s)
    assert type(b).__name__.startswith('Fused') and float(a.evd.sum()) > 0.
    if mat == 'breaks':
        assert 0 < int((~a.active).sum()) < a.ne
    for k in STATE:
        x, y = getattr(a, k), getattr(b, k).cpu()
        assert float((x - y).abs().max()) <= 1e-9 * float(x.abs().max()), k
    for x, y in ((s[0].v, s[1].v), (s[0].w, s[1].w), (a.stable_dt_current(s[0]), b.stable_dt_current(s[1]))):
        y, fin = y.cpu(), torch.isfinite(x)
        assert torch.equal(fin, torch.isfinite(y)) and float((x - y)[fin].abs().max()) <= 1e-9 * float(x[fin].abs().max())


def test_same_bits_for_every_instruction_set():
    r"""Fully integrated shell; the loop for one element at a time, that of CUDA, to round-off"""
    out = {}
    for isa in ('base', 'avx2', 'avx512', 'scalar'):
        m = model('shell4fi', j2(), compiled=True, speed=40.)
        s = CrashSolver(m)
        try:
            m.blocks[0].isa = isa
        except RuntimeError:
            continue                                           # not on this processor
        for _ in range(60):
            s.step()
        out[isa] = [s.v.clone(), s.w.clone(), m.blocks[0].evd.clone(), m.blocks[0]._qbv.clone()]
    scalar = out.pop('scalar')
    assert all(torch.equal(a, b) for q in out.values() for a, b in zip(q, out['base']))
    assert all(float((a - b).abs().max()) <= 1e-10 * float(b.abs().max()) for a, b in zip(scalar, out['base']))


# -------------------------------------------------------------------------------------------------- energy, stability
@pytest.mark.parametrize('kind', sorted(SHELLS))
def test_energy_balance_and_decay(kind):
    r"""A free elastic sheet with one increment for all steps keeps `v_{n-1/2} M v_{n+1/2} / 2 + E_n`, the energy that central differences
    conserve; ``evd`` is part of `E_n` and takes a good share of it, the momentum stays. Without the viscosity ``evd`` is zero"""
    m = model(kind, speed=0.02, **({} if kind in ('qeph', 'shell4fi') else {'hm': 0., 'hf': 0., 'hr': 0.} if kind == 'shell4' else {}))
    s, b = CrashSolver(m), m.blocks[0]
    p0, dt, total = (s.mass[:, None] * s.v).sum(0), 0.8 * s.next_dt(), []
    for i in range(300):
        v, w, e = s.v.clone(), s.w.clone(), float(b.eint.sum())
        s.step(dt)
        total.append(e + 0.5 * float((s.mass[:, None] * v * s.v).sum() + (s.Ir[:, None] * w * s.w).sum()))
    assert np.ptp(total[2:]) < 1e-5 * total[2]
    assert float(b.evd.sum()) > 0.15 * total[2]
    assert float(((s.mass[:, None] * s.v).sum(0) - p0).abs().max()) < 1e-10 * float(s.mass.sum()) * 0.02
    s0 = run(model(kind, b1=0.), 50)
    assert float(s0.model.blocks[0].evd.abs().sum()) == 0. and s0.model.blocks[0]._qbv is None


def test_rigid_motion_gives_no_viscous_force():
    r"""A sheet that turns at constant speed. What is left comes from the finite angle of one increment: its share of the kinetic energy falls
    with the square of the angular velocity"""
    for kind in SHELLS:
        share = []
        for f in (1., 0.1):
            m = model(kind, speed=0.)
            w = f * np.array([3., 2., 1.])
            m.v0 = np.cross(w, m.X0 - m.X0.mean(0))
            m.w0 = np.tile(w, (len(m.X0), 1))
            s = run(m, 200)
            share.append(float(m.blocks[0].evd.sum()) / s.E['ALLKE'])
        assert share[0] < 1e-4 and share[1] < 2e-6, kind


@pytest.mark.parametrize('t', [0.5, 2., 8.])
@pytest.mark.parametrize('kind', sorted(SHELLS))
def test_stable_time_step(kind, t):
    r"""One element alone: with ``x' = v`` at the half steps and the viscous force of the last half step, the amplification matrix of the increment
    0.9 dt has no eigenvalue above 1, with a coefficient up to twice the default one"""
    X = np.array([(0, 0, 0), (11, 1, 0), (12, 9, 0), (-1, 7, 0)], float)[:3 if kind == 'shell3' else 4]
    damping = []
    for b1 in (0., 0.06, 0.12):
        k = dict(dn=0.) if kind in ('qeph', 'shell4fi') else {}
        b = SHELLS[kind](np.arange(len(X))[None], t, ElasticPlaneStress(E, NU, RHO), N=5, thickness_rule='simpson', **k)
        b.b_lin = b1
        T = lambda a: torch.as_tensor(np.array(a, float))
        n = len(X)

        def force(u, h):                                       # force after one increment h with the velocity u / h
            s = types.SimpleNamespace(dev=torch.device('cpu'), dtype=torch.float64, nn=n, X0=T(X), u=T(u[:, :3]), v=T(u[:, :3] / h),
                                      w=T(u[:, 3:] / h), fint=torch.zeros(n, 3, dtype=torch.float64), mint=torch.zeros(n, 3, dtype=torch.float64))
            b.setup(s)
            b.forces(s, h)
            return torch.cat((s.fint, s.mint), 1).numpy().ravel(), s
        d = 1e-7
        unit = np.eye(6 * n).reshape(-1, n, 6) * d
        big = np.array([force(u, 1e3)[0] for u in unit]).T / d                  # the stiffness: the viscosity goes with 1 / h
        C = (np.array([force(u, 1e-4)[0] for u in unit]).T / d - big) * 1e-4
        m, i = (q.numpy() for q in b.masses(torch.ones(1, dtype=torch.float64)))
        im = 1. / np.stack((m, m, m, i, i, i), 1).ravel()
        h = 0.9 * float(b.stable_dt()[0])
        K, C, one = im[:, None] * big, im[:, None] * C, np.eye(6 * n)
        # (v, u): v1 = v0 - h (K u0 + C v0), u1 = u0 + h v1
        G = np.block([[one - h * C, -h * K], [h * (one - h * C), one - h * h * K]])
        assert np.abs(np.linalg.eigvals(G)).max() < 1. + 1e-5, (b1, np.abs(np.linalg.eigvals(G)).max())
        damping.append(np.trace(C))
    assert damping[2] - damping[0] == pytest.approx(2. * (damping[1] - damping[0]), rel=1e-6) and damping[1] > damping[0]


# --------------------------------------------------------------------------------------------------------- the rest
@pytest.mark.parametrize('compiled', [False, True])
@pytest.mark.parametrize('kind', sorted(SHELLS))
def test_restart(kind, compiled, tmp_path):
    r"""Continued from a file: the same bits as without the interruption, the viscous resultants of the last increment included"""
    a = run(model(kind, j2(), compiled=compiled, speed=40.), 80)
    b = run(model(kind, j2(), compiled=compiled, speed=40.), 40)
    save_restart(b, str(tmp_path / 'a.rst'))
    c = CrashSolver(model(kind, j2(), compiled=compiled, speed=40.))
    load_restart(c, str(tmp_path / 'a.rst'))
    for _ in range(40):
        c.step()
    for k in ('evd', '_qbv', 'eint', 'sig'):
        assert torch.equal(getattr(a.model.blocks[0], k), getattr(c.model.blocks[0], k)), k
    assert torch.equal(a.v, c.v)


def test_mass_scaling_scales_the_viscosity():
    r"""Four times the mass of all elements: twice the viscous resultant, as measured on Abaqus"""
    a, b = CrashSolver(model('shell4')), model('shell4')
    b.dt_min_target = 0.9 * 2. * float(a.dt_elem) * 1.3
    b = CrashSolver(b)
    scale = (b.model.dt_min_target / 0.9 / a.model.blocks[0].stable_dt()) ** 2
    assert float(scale.min()) > 1.
    assert torch.allclose(b.model.blocks[0]._kbv, a.model.blocks[0]._kbv * scale.sqrt()[:, None], rtol=1e-12)


def test_errors():
    m = model('shell4')
    for b in (-0.1, float('inf'), float('nan')):
        with pytest.raises(ValueError, match='b1'):
            set_shell_viscosity(m, b)
    with pytest.raises(ValueError, match='not a Shell3'):
        set_shell_viscosity(m, 0.06, blocks=[object()])


DECK = """*HEADING
*NODE, NSET=ALL
1, 0., 0., 0.
2, 10., 0., 0.
3, 10., 10., 0.
4, 0., 10., 0.
5, 20., 0., 0.
6, 20., 10., 0.
7, 30., 0., 0.
*ELEMENT, TYPE=S4, ELSET=A
1, 1, 2, 3, 4
*ELEMENT, TYPE=S4R, ELSET=B
2, 2, 5, 6, 3
*ELEMENT, TYPE=S3R, ELSET=C
3, 5, 7, 6
*SECTION CONTROLS, NAME=HALF
%s
*SHELL SECTION, ELSET=A, MATERIAL=M, CONTROLS=HALF
1., 5
*SHELL SECTION, ELSET=B, MATERIAL=M
1., 5
*SHELL SECTION, ELSET=C, MATERIAL=M
1., 5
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


@pytest.mark.parametrize('controls, step, want', [
    (', , , 0.5, 0.', '', (0.03, 0.06, 0.06)), ('', '', (0.06,) * 3), ('', '*BULK VISCOSITY\n', (0.06,) * 3),
    ('', '*BULK VISCOSITY\n0.1, 1.\n', (0.1,) * 3), (', , , 0.', '*BULK VISCOSITY\n0.1\n', (0., 0.1, 0.1)),
    ('', '*BULK VISCOSITY\n, 1.2\n', (0.,) * 3), ('', '*BULK VISCOSITY\n0., 0.\n', (0.,) * 3)])
def test_reader(controls, step, want, tmp_path):
    r"""Defaults without the keyword or without its data line; an entry left out of the line is zero (Abaqus 2021, Keywords Guide); the factor of
    the section controls holds for its section; the report says it"""
    from crashproof.explicit.from_abaqus import model_from_abaqus
    p = tmp_path / 'a.inp'
    p.write_text(DECK % (controls, step))
    m = model_from_abaqus(str(p))
    got = {type(b).__name__: b.b_lin for b in m.blocks if hasattr(b, 'b_lin')}
    assert [got[k] for k in ('Shell4FI', 'Shell4', 'Shell3')] == pytest.approx(want)
    text = ' '.join(r['message'] for r in m.abaqus.report_all())
    assert 'linear part in shells' in text and ('no *BULK VISCOSITY, the defaults' in text) == (step == '')
    assert ('times 0.5' in text) == controls.startswith(', , , 0.5')
    s = CrashSolver(m)
    s.step()
    assert all((b._qbv is not None) == (b.b_lin > 0.) for b in m.blocks if hasattr(b, 'b_lin'))


def test_column_that_folds_against_abaqus():
    r"""A plastic column crushed by 27 mm, through the reader: viscous energy, plastic work and internal energy of Abaqus, and no viscous energy with zero.
    With the shear field and the rotary inertia of before 2026-12-30; those of the reader are in ``test_shell4fi_abaqus.py``"""
    import column
    with open(os.path.join(os.path.dirname(column.__file__), 'column.json')) as f:
        r = json.load(f)['plastic']
    q = column.run('plastic', kinematics='qbat', shear_field='assumed', rotary='area')
    for k, rel in (('ALLVD', 0.06), ('ALLPD', 0.005), ('ALLIE', 0.01)):
        assert np.interp(r['time'][15:], q['time'], q[k]) == pytest.approx(np.array(r[k][15:]), rel=rel), k
    assert column.run('plastic', 0.)['ALLVD'][-1] == 0.
