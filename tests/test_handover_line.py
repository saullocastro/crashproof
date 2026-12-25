r"""Hand-over of a preloaded state for fibre beams and trusses (:mod:`crashproof.explicit.handover`)

A static state is computed, written, read and given to a new model, which has to stay at rest with the
state of the points, the lengths before the preload and the masses of the first model.
"""
import numpy as np
import pytest
import torch

from crashproof.explicit.beam import Beam
from crashproof.explicit.beam_sections import abaqus_section
from crashproof.explicit.damping import RayleighDamping, add_damping
from crashproof.explicit.fibre_beam import FibreBeam
from crashproof.explicit.fused_shell import fuse_model
from crashproof.explicit.handover import PreloadState, apply_state, read_state, state_from_solver, write_state
from crashproof.explicit.model import Amplitude, CrashModel, Prescribed
from crashproof.explicit.plane_stress import JohnsonCookHardening
from crashproof.explicit.pretension import ElementCut, PretensionSection, add_pretension
from crashproof.explicit.quadratic_beam import QuadraticBeam
from crashproof.explicit.solver import CrashSolver
from crashproof.explicit.truss import Truss

E, NU, RHO = 210000., 0.3, 7.85e-9
NE, L, AREA = 4, 20., 78.5
ALL = (0, 1, 2, 3, 4, 5)


def _bar(kind, n=NE, **kw):
    r"""A bar of ``n`` elements along z: coordinates and block"""
    X = np.zeros((n + 1, 3))
    X[:, 2] = np.linspace(0, L, n + 1)
    c = np.c_[np.arange(n), np.arange(1, n + 1)]
    if kind == 'truss':
        return X, Truss(c, AREA, E, NU, RHO, **kw)
    kw.setdefault('section', abaqus_section('CIRC', (5.,)))
    return X, FibreBeam(c, kw.pop('section'), E, NU, RHO, **kw)


def _model(X, blk, pres, T):
    return CrashModel(X, rot=np.full(len(X), not isinstance(blk, Truss)), blocks=[blk], prescribed=pres, T=T)


def _ends(kind):
    r"""Ends held"""
    return [Prescribed(np.array([0, NE]), ALL if kind == 'fibre' else (0, 1, 2))]


@pytest.mark.parametrize('ext', ['.h5', '.npz'])
@pytest.mark.parametrize('kind,kw', [('fibre', {}), ('fibre', dict(shear='elastic', section_poisson=0.5)), ('truss', {}),
                                     ('truss', dict(area='incompressible'))])
def test_bolt_at_rest(tmp_path, ext, kind, kw):
    r"""Bolt tightened to 10 kN, state file, new model with the section locked: at rest as for ``Beam``

    Kinetic energy below 1e-9 of the strain energy and force drift 1e-9, as in ``tests/test_pretension.py``.
    Stresses, lengths and masses are those of the first model (1e-12), and so is the elastic energy, to the
    strain `F/(E A) = 6e-4` (the energy of the first run is a sum over the increments)."""
    X, blk = _bar(kind, **kw)
    m = _model(X, blk, _ends(kind), 3e-4)
    add_pretension(m, PretensionSection(ElementCut(blk, 1), force=1e4, t_lock=1e-4, damping_ratio=0.7, name='bolt'))
    add_damping(m, RayleighDamping(alpha=2e5))
    s = CrashSolver(m)
    s.run()
    write_state(tmp_path / ('s' + ext), state_from_solver(s))
    st = read_state(tmp_path / ('s' + ext))
    X, b2 = _bar(kind, **kw)
    m2 = _model(X, b2, _ends(kind), 2e-4)
    hook = apply_state(m2, st)
    sec = PretensionSection(ElementCut(b2, 1), mode='locked', delta0=st.pretension['bolt']['delta'], name='bolt')
    add_pretension(m2, sec)
    s2 = CrashSolver(m2)
    assert hook.report == {'fibre_beam' if kind == 'fibre' else 'truss': NE}
    assert torch.allclose(b2.L0, blk.L0, rtol=1e-12, atol=0.) and torch.allclose(b2.Lold, blk.Lold, rtol=1e-12, atol=0.)
    assert float(s2.mass.sum()) == pytest.approx(float(s.mass.sum()), rel=1e-12)
    F, F0 = (b.F.reshape(NE, -1)[:, 0] for b in (b2, blk))
    assert torch.allclose(F, F0, rtol=1e-12, atol=0.)
    f0, e0 = F.clone(), s2.E['ALLIE']
    assert e0 == pytest.approx(s.E['ALLIE'], rel=1e4 / (E * AREA))
    s2.run()
    assert s2.E['ALLKE'] < 1e-9 * e0
    assert torch.allclose(b2.F.reshape(NE, -1)[:, 0], f0, rtol=1e-9, atol=0.)


@pytest.mark.parametrize('shear,axes,fused', [('integrated', 'chord', False), ('elastic', 'chord', False), ('elastic', 'section', False),
                                              ('elastic', 'section', True)])
def test_bent_and_twisted_plastic_beam(shear, axes, fused):
    r"""Cantilever bent, twisted and stretched into the plastic range: the state of the points passes to a new
    model with the end held there, which stays at rest

    Plastic strains, stresses and axes are equal at the start (1e-12), the section forces to 1e-9 (stresses on
    the yield surface are returned to it once more), and the kinetic energy stays below 1e-9 of the strain
    energy. ``fused``: both models with the compiled block. A reversed end displacement then gives the same end force as the first model that goes on, to 1e-3
    (the damped vibration of the loading)."""
    sec = abaqus_section('RECT', (3., 5.))
    hard = lambda: JohnsonCookHardening(a=300., b=500., n=1.)
    end = np.array([0.6, 0.3, 0.05, 0.02, 0.02, 0.15])
    back = 0.8
    T, T2 = 6e-4, 6e-4

    def make(pres, T):
        X, b = _bar('fibre', section=sec, hardening=hard(), shear=shear, shear_axes=axes)
        m = _model(X, b, [Prescribed(np.array([0]), ALL)] + pres, T)
        assert not fused or fuse_model(m, strict=True) == 1
        add_damping(m, RayleighDamping(alpha=1e5))
        return m, b
    ramp = Amplitude('table', t=np.array([0., 2e-4, T + 1e-5, T + 3e-4, 1.]), f=np.array([0., 1., 1., back, back]))
    m, b = make([Prescribed(np.array([NE]), ALL, 'displacement', end[None], ramp)], T)
    s = CrashSolver(m)
    s.run()
    assert float(b.svf[..., 0].max()) > 0.01 and s.E['ALLKE'] < 1e-9 * s.E['ALLIE']
    st = state_from_solver(s)
    m2, b2 = make([Prescribed(np.array([NE]), ALL)], 1e-4)
    apply_state(m2, st)
    s2 = CrashSolver(m2)
    assert torch.equal(b2.alive, b.alive)
    for k in ('svf', 'Fel', 'Mel'):
        x, y = getattr(b2, k), getattr(b, k)
        assert float((x - y).abs().max()) <= 1e-12 * float(y.abs().max()), k
    assert axes == 'chord' or (float(b.gam.abs().max()) > 1e-4 and torch.allclose(b2.gam, b.gam, rtol=1e-12, atol=1e-16))
    top = float(b.sigf.abs().max())
    assert torch.allclose(b2.sigf, b.sigf, rtol=0., atol=1e-9 * top)
    assert torch.allclose(b2.triad, b.triad, rtol=0., atol=1e-12)
    assert torch.allclose(b2.F, b.F, rtol=0., atol=1e-9 * float(b.F.abs().max()))
    assert torch.allclose(b2.M, b.M, rtol=0., atol=1e-9 * float(b.M.abs().max()))
    e0 = s2.E['ALLIE']
    s2.run()
    assert s2.E['ALLKE'] < 1e-9 * e0
    # both go back
    m3, b3 = make([Prescribed(np.array([NE]), ALL, 'displacement', (back - 1.) * end[None],
                              Amplitude('table', t=np.array([0., 1e-5, 3e-4, 1.]), f=np.array([0., 0., 1., 1.])))], T2)
    apply_state(m3, st)
    s3 = CrashSolver(m3)
    s3.run()
    m.T = T + T2
    s.run()
    assert torch.allclose(b3.F, b.F, rtol=0., atol=1e-3 * float(b.F.abs().max()))
    assert torch.allclose(b3.M, b.M, rtol=0., atol=1e-3 * float(b.M.abs().max()))


HARD = dict(yield_a=300., hard_b=500., hard_n=0.6)


def _cantilever(pres, T, **kw):
    r"""Four ``Beam`` elements along z, clamped at node 0, with mass damping"""
    X = np.zeros((NE + 1, 3))
    X[:, 2] = np.linspace(0, L, NE + 1)
    b = Beam(np.c_[np.arange(NE), np.arange(1, NE + 1)], 15., 31.25, 11.25, 30., E, NU, RHO, **{**HARD, **kw})
    m = _model(X, b, [Prescribed(np.array([0]), ALL)] + pres, T)
    add_damping(m, RayleighDamping(alpha=1e5))
    return m, b


BEND = np.array([0.6, 0.3, 0.05, 0.02, 0.02, 0.15])


@pytest.mark.parametrize('ext, kw, bend', [('.h5', {}, BEND), ('.npz', {}, BEND),
                                           ('.h5', dict(twist_axial='average'), BEND * [1., 1., 1., 1., 1., 4.])])
def test_plastic_beam_starts_plastic(tmp_path, ext, kw, bend):
    r"""A ``Beam`` bent, twisted and stretched into the plastic range and handed over starts with its plastic strain

    The state read from the file is that of the first model bit for bit (plastic strain, forces, moments, axes,
    removal). Held at its end the new model stays at rest (kinetic energy below 1e-9 of the strain energy).
    Loaded further, both models give the same end forces and plastic strain to 1e-9 (measured 3e-12): the state has the length before the
    preload, which also sets the masses, and the accumulated twist with the strain of finite twist. Without ``epsp`` in the state the new beam yields again at the
    first yield stress and its plastic strain grows from zero, so the resultants are more than 5 % off."""
    T, T2, on = 6e-4, 3e-4, 1.5
    ramp = Amplitude('table', t=np.array([0., 2e-4, T + 1e-5, T + T2, 1.]), f=np.array([0., 1., 1., on, on]))
    m, b = _cantilever([Prescribed(np.array([NE]), ALL, 'displacement', bend[None], ramp)], T, **kw)
    s = CrashSolver(m)
    s.run()
    assert float(b.epsp.max()) > 0.01 and s.E['ALLKE'] < 1e-9 * s.E['ALLIE']
    write_state(tmp_path / ('s' + ext), state_from_solver(s))
    st = read_state(tmp_path / ('s' + ext))
    # at rest
    m2, b2 = _cantilever([Prescribed(np.array([NE]), ALL)], 1e-4, **kw)
    apply_state(m2, st)
    s2 = CrashSolver(m2)
    for k in ('epsp', 'off', 'active'):
        assert torch.equal(getattr(b2, k), getattr(b, k)), k
    one = torch.ones(NE, dtype=torch.float64)
    assert torch.equal(b2.L0, b.L0) and torch.equal(b2.masses(one)[0], b.masses(one)[0])
    d = st.elements['beam']
    assert np.array_equal(d['epsp'], b.epsp.numpy()) and np.array_equal(d['axes'], b.triad.numpy())
    assert np.array_equal(d['force_local'], b.F.numpy()) and np.array_equal(d['moment_local'], b.M[:, [1, 2, 0]].numpy())
    e0 = s2.E['ALLIE']
    s2.run()
    assert s2.E['ALLKE'] < 1e-9 * e0 and torch.allclose(b2.epsp, b.epsp, rtol=0., atol=1e-12)
    # loaded further
    m.T = T + T2
    s.run()

    def go_on(st):
        m3, b3 = _cantilever([Prescribed(np.array([NE]), ALL, 'displacement', (on - 1.) * bend[None],
                                         Amplitude('table', t=np.array([0., 1e-5, T2, 1.]), f=np.array([0., 0., 1., 1.])))], T2, **kw)
        apply_state(m3, st)
        CrashSolver(m3).run()
        r = lambda x: torch.cat((x.F / x.F.abs().max(), x.M / x.M.abs().max()), 1)
        q = torch.cat((b.F / b.F.abs().max(), b.M / b.M.abs().max()), 1)
        p = torch.cat((b3.F / b.F.abs().max(), b3.M / b.M.abs().max()), 1)
        return float((p - q).abs().max()), float((b3.epsp - b.epsp).abs().max() / b.epsp.max())
    f, e = go_on(st)
    assert f < 1e-9 and e < 1e-9
    d.pop('epsp')
    f, e = go_on(st)
    assert f > 0.05 and e > 0.05


def test_restart_of_a_plastic_beam_half_way(tmp_path):
    r"""A run of a plastic ``Beam`` continued from a restart file half way equals the run in one go, bit for bit

    Bending, twist and tension with hardening and strain-rate effect; the first element reaches ``eps_max`` and is
    being removed when the file is written."""
    from crashproof.explicit.restart import load_restart, save_restart

    def make():
        ramp = Amplitude('table', t=np.array([0., 3e-4, 1.]), f=np.array([0., 1., 1.]))
        m, b = _cantilever([Prescribed(np.array([NE]), ALL, 'displacement', 3. * BEND[None], ramp)], 3e-4, eps_max=0.03,
                           hard_c=0.02, eps_dot0=1.)
        return CrashSolver(m), b
    s, b = make()
    while not bool(((b.off < 1.) & (b.off > 0.)).any()):
        s.step()
    n = s.inc
    assert float(b.epsp.max()) >= 0.03 and s.t < 0.9 * s.model.T
    save_restart(s, str(tmp_path / 'half.rst'))
    s2, b2 = make()
    load_restart(s2, str(tmp_path / 'half.rst'))
    assert s2.inc == n and torch.equal(b2.epsp, b.epsp) and torch.equal(b2.off, b.off)
    st = state_from_solver(s).elements['beam']          # the state file carries the removal too
    assert np.array_equal(st['removal'], b.off.numpy()) and st['active'].all()
    s.run()
    s2.run()
    assert s.inc == s2.inc and not bool(b.active.all())
    for k in ('F', 'M', 'epsp', 'off', 'active', 'triad', 'eint', 'edis'):
        assert torch.equal(getattr(b2, k), getattr(b, k)), k
    for k in ('u', 'v', 'w', 'a', 'wdot', 'fint', 'mint'):
        assert torch.equal(getattr(s2, k), getattr(s, k)), k
    assert s2.E == s.E


def _quadratic(pres, T, n=2, **kw):
    r"""Two quadratic elements along z, slightly curved, clamped at node 0, with mass damping"""
    X = np.zeros((2 * n + 1, 3))
    X[:, 2] = np.linspace(0, L, 2 * n + 1)
    X[:, 0] = 0.3 * np.sin(np.pi * X[:, 2] / L)
    kw = {**dict(hardening=JohnsonCookHardening(a=300., b=500., n=1.), scf=1e-4), **kw}
    b = QuadraticBeam([[2 * i, 2 * i + 1, 2 * i + 2] for i in range(n)], abaqus_section('RECT', (3., 5.)), E, NU, RHO, **kw)
    m = _model(X, b, [Prescribed(np.array([0]), ALL)] + pres, T)
    add_damping(m, RayleighDamping(alpha=1e5))
    return m, b


@pytest.mark.parametrize('ext, kw', [('.h5', {}), ('.npz', dict(shear='integrated', section_poisson=0.5)),
                                     ('.h5', dict(twist_axial='average', release=[[False] * 3, [False, False, True]]))])
def test_plastic_quadratic_beam(tmp_path, ext, kw):
    r"""A ``QuadraticBeam`` bent, twisted and stretched into the plastic range and handed over: the state of its points passes to the
    new model, which stays at rest (kinetic energy below 1e-9 of the strain energy)

    The state read from the file is that of the first model bit for bit; lengths before the preload and masses are
    equal, section forces to 1e-9 (stresses on the yield surface are returned to it once more). Loaded further, both models give the
    same forces and plastic strains to 1e-7 (the tolerances of ``test_plastic_beam_starts_plastic`` with the return of the
    points); without the plastic strain in the state they are more than 1 % off."""
    T, T2, on = 8e-4, 4e-4, 1.5
    end = np.array([4])
    ramp = Amplitude('table', t=np.array([0., 2e-4, T + 1e-5, T + T2, 1.]), f=np.array([0., 1., 1., on, on]))
    m, b = _quadratic([Prescribed(end, ALL, 'displacement', BEND[None], ramp)], T, **kw)
    s = CrashSolver(m)
    s.run()
    assert float(b.peeq().max()) > 0.01 and s.E['ALLKE'] < 1e-9 * s.E['ALLIE']
    write_state(tmp_path / ('s' + ext), state_from_solver(s))
    st = read_state(tmp_path / ('s' + ext))
    d = st.elements['quadratic_beam']
    assert np.array_equal(d['stress'], b.sigf.numpy()) and np.array_equal(d['epsp'], b.svf[..., 0].numpy())
    m2, b2 = _quadratic([Prescribed(end, ALL)], 1e-4, **kw)
    hook = apply_state(m2, st)
    s2 = CrashSolver(m2)
    assert hook.report == dict(quadratic_beam=2)
    assert torch.allclose(b2.L0, b.L0, rtol=1e-14, atol=0.) and torch.allclose(b2._m, b._m, rtol=1e-14, atol=0.)
    p, q = b2.points, b.points
    assert torch.equal(p.svf, q.svf) and torch.equal(p.alive, q.alive) and torch.equal(p.triad, q.triad)
    for k in ('F', 'M'):
        assert torch.allclose(getattr(p, k), getattr(q, k), rtol=0., atol=1e-9 * float(getattr(q, k).abs().max())), k
        assert torch.allclose(getattr(b2, k), getattr(b, k), rtol=0., atol=1e-9 * float(getattr(q, k).abs().max())), k
    e0 = s2.E['ALLIE']
    s2.run()
    assert s2.E['ALLKE'] < 1e-9 * e0
    m.T = T + T2
    s.run()

    def go_on(st):
        m3, b3 = _quadratic([Prescribed(end, ALL, 'displacement', (on - 1.) * BEND[None],
                                        Amplitude('table', t=np.array([0., 1e-5, T2, 1.]), f=np.array([0., 0., 1., 1.])))], T2, **kw)
        apply_state(m3, st)
        CrashSolver(m3).run()
        r = [float((x - y).abs().max() / y.abs().max()) for x, y in
             ((b3.points.F, q.F), (b3.points.M, q.M), (b3.points.svf[..., 0], q.svf[..., 0]))]
        return max(r)
    assert go_on(st) < 1e-7
    d.pop('epsp')
    assert go_on(st) > 0.01


@pytest.mark.parametrize('shear', ['integrated', 'elastic'])
def test_resultants_start_a_quadratic_beam(shear):
    r"""Section forces of the two integration points (``SF``, ``SM`` of an Abaqus B32) start a quadratic beam with these forces (1e-10)"""
    X = np.zeros((3, 3))
    X[:, 2] = np.linspace(0, L, 3)
    F = np.array([[[900., 40., -30.], [900., 40., -30.]]])
    M = np.array([[[300., -200., 150.], [100., -100., 150.]]])
    st = PreloadState(dict(id=np.arange(3), u=np.zeros((3, 3))),
                      dict(quadratic_beam=dict(id=np.array([0]), force_local=F, moment_local=M)))
    b = QuadraticBeam([[0, 1, 2]], abaqus_section('RECT', (3., 5.)), E, NU, RHO, shear=shear)
    m = _model(X, b, [Prescribed(np.arange(3), ALL)], 1e-5)
    apply_state(m, st)
    s = CrashSolver(m)
    p = b.points
    assert p.F.numpy() == pytest.approx(F[0], rel=1e-10) and p.M[:, [1, 2, 0]].numpy() == pytest.approx(M[0], rel=1e-10)
    assert b.F[0].numpy() == pytest.approx(F[0].mean(0), rel=1e-10) and s.E['ALLIE'] == pytest.approx(float(p.eint.sum()))
    assert s.E['ALLIE'] > 0.


def test_quadratic_beams_with_other_sections(tmp_path):
    r"""Two blocks of quadratic beams with other numbers of section points share a group of the state file: every block gets its own points"""
    secs = [abaqus_section('RECT', (3., 5.)), abaqus_section('CIRC', (2.,))]

    def make():
        X = np.zeros((5, 3))
        X[:, 0] = np.arange(5) * 10.
        bl = [QuadraticBeam([[2 * i, 2 * i + 1, 2 * i + 2]], q, E, NU, RHO) for i, q in enumerate(secs)]
        return CrashModel(X, rot=np.ones(5, bool), blocks=bl, T=2e-5, prescribed=[
            Prescribed(np.array([0]), ALL), Prescribed(np.array([4]), (0, 2, 4), 'velocity', [[1000., 300., 20.]])]), bl
    m, a = make()
    s = CrashSolver(m)
    s.run()
    write_state(tmp_path / 's.h5', state_from_solver(s))
    st = read_state(tmp_path / 's.h5')
    assert st.elements['quadratic_beam']['npoints'].tolist() == [q.np for q in secs]
    m, b = make()
    apply_state(m, st)
    CrashSolver(m)
    for x, y in zip(b, a):
        assert float(y.F.abs().max()) > 0. and torch.allclose(x.points.sigf, y.points.sigf, rtol=1e-12, atol=1e-9)


def _stretch(b, st, u, T=1e-4):
    r"""One bar element of length 20 from the state ``st`` (or none) with the end moved by ``u``"""
    X = np.array([[0., 0., 0.], [0., 0., L]])
    m = _model(X, b, [Prescribed(np.array([0]), (0, 1, 2)), Prescribed(np.array([1]), (0, 1)),
                      Prescribed(np.array([1]), (2,), 'displacement', u, Amplitude('smooth', T=T))], T)
    if st is not None:
        apply_state(m, st)
    s = CrashSolver(m)
    s.run()
    return s


def test_truss_keeps_its_strain_plasticity_and_gap():
    r"""Truss state: plastic strain, area, gap and strain limit count from the length before the preload

    A bar stretched by 2 % and handed over is stretched by another 2 %: force, area, plastic strain and
    logarithmic strain are those of 4 % at once, to the first-order error `\nu^2 \varepsilon \Delta\varepsilon = 5e-6` of the
    area update (increments `\Delta\varepsilon` of up to 1.3e-3), and it breaks at the strain limit 0.03. A bar with a gap of 1 that is closed by 1.2 keeps its compression, and opened by 0.3 it is
    slack again."""
    mk = lambda **k: Truss([[0, 1]], AREA, E, NU, RHO, hardening=JohnsonCookHardening(a=300., b=500., n=1.), **k)
    a, b, one = mk(), mk(), mk()
    st = state_from_solver(_stretch(a, None, 0.02 * L))
    assert float(a.epsp) > 0.015
    _stretch(b, st, 0.02 * L)
    _stretch(one, None, 0.04 * L, 2e-4)
    for k in ('F', 'area_now', 'epsp', 'L0', 'Lold'):
        assert float(getattr(b, k)) == pytest.approx(float(getattr(one, k)), rel=5e-6), k
    c = mk(eps_t=0.03)
    _stretch(c, st, 0.005 * L)
    assert bool(c.active[0])
    c = mk(eps_t=0.03)
    _stretch(c, st, 0.02 * L)
    assert not bool(c.active[0])
    d, e = mk(gap=1.), mk(gap=1.)
    st = state_from_solver(_stretch(d, None, -1.2))
    s = _stretch(e, st, 0.)
    assert float(d.F) < 0. and float(e.F) == pytest.approx(float(d.F), rel=1e-9) and s.E['ALLIE'] > 0.
    e = mk(gap=1.)
    _stretch(e, st, 0.3)
    assert float(e.F) == 0.


@pytest.mark.parametrize('shear', ['integrated', 'elastic'])
@pytest.mark.parametrize('section', [('RECT', (3., 5.)), ('CIRC', (2.,)), ('L', (10., 8., 1., 1.5)), ('PIPE', (5., 1.))])
def test_resultants_start_a_fibre_beam(section, shear):
    r"""A ``beam`` group (section forces, as Abaqus writes for B31) starts a fibre beam with these forces (1e-10)

    The stresses are the elastic ones: their energy is that of a ``Beam`` for the axial force and the bending of
    a symmetric section (1e-10), and forces beyond the yield stress warn."""
    sec = abaqus_section(*section)
    F, M = np.array([[900., 40., -30.]]), np.array([[300., -200., 150.]])
    st = PreloadState(dict(id=np.arange(2), u=np.zeros((2, 3))), dict(beam=dict(id=np.array([0]), force_local=F, moment_local=M)))

    def start(st, **k):
        X, b = _bar('fibre', 1, section=sec, shear=shear, **k)
        m = _model(X, b, [Prescribed(np.array([0, 1]), ALL)], 1e-5)
        apply_state(m, st)
        return CrashSolver(m), b
    s, b = start(st)
    assert b.F[0].tolist() == pytest.approx(F[0].tolist(), rel=1e-10)
    assert b.M[0, [1, 2, 0]].tolist() == pytest.approx(M[0].tolist(), rel=1e-10)
    if shear == 'elastic':                       # tilt of the section axes from the elastic shears
        b = start(st, shear_axes='section')[1]
        assert (b.gam * torch.stack(b._shear_yz(b.Lold), 1))[0].tolist() == pytest.approx(F[0, 1:].tolist(), rel=1e-12)
    if section[0] != 'L':
        st.elements['beam'].update(force_local=F * [1., 0., 0.], moment_local=M * [1., 1., 0.])
        s, b = start(st)
        ref = 0.5 * L / E * (F[0, 0] ** 2 / sec.area + M[0, 0] ** 2 / sec.Iyy + M[0, 1] ** 2 / sec.Izz)
        assert s.E['ALLIE'] == pytest.approx(ref, rel=1e-10)
    st.elements['beam']['force_local'] = np.array([[400. * sec.area, 0., 0.]])
    with pytest.warns(UserWarning, match='above the yield stress'):
        start(st, hardening=JohnsonCookHardening(a=300., b=500., n=1.))


def test_mixed_blocks_and_errors(tmp_path):
    r"""Blocks with other sections share a group (points filled with zeros); a ``Beam`` keeps its own group;
    a state for a section with other points raises ``ValueError``, one for missing elements ``KeyError``"""
    secs = [abaqus_section('RECT', (3., 5.)), abaqus_section('CIRC', (2.,))]
    assert secs[0].np != secs[1].np

    def make(secs):
        X = np.array([[0., 0, 0], [20, 0, 0], [40, 0, 0], [60, 0, 0], [80, 0, 0]])
        bl = [FibreBeam([[0, 1]], secs[0], E, NU, RHO), FibreBeam([[1, 2]], secs[1], E, NU, RHO, shear='elastic'),
              Beam([[2, 3]], 10., 20., 20., 40., E, NU, RHO), Truss([[3, 4]], 10., E, NU, RHO)]
        m = CrashModel(X, rot=np.ones(5, bool), blocks=bl, T=2e-5,
                       prescribed=[Prescribed(np.array([0]), ALL), Prescribed(np.array([4]), (0,), 'velocity', 1000.)])
        return m, bl
    m, bl = make(secs)
    s = CrashSolver(m)
    s.run()
    write_state(tmp_path / 's.npz', state_from_solver(s))
    st = read_state(tmp_path / 's.npz')
    assert sorted(st.elements) == ['beam', 'fibre_beam', 'truss']
    assert st.elements['fibre_beam']['npoints'].tolist() == [q.np for q in secs]
    m2, b2 = make(secs)
    hook = apply_state(m2, st)
    CrashSolver(m2)
    assert hook.report == dict(beam=1, fibre_beam=2, truss=1)
    for x, y in zip(b2, bl):
        assert torch.allclose(x.F, y.F, rtol=1e-12, atol=1e-9)
    assert torch.equal(b2[1].Fel, bl[1].Fel)
    m2, _ = make(secs[::-1])
    apply_state(m2, st)
    with pytest.raises(ValueError, match='section points'):
        CrashSolver(m2)
    m2, b2 = make(secs)
    m2.blocks = b2[:3]
    apply_state(m2, st)
    with pytest.raises(KeyError, match='truss'):
        CrashSolver(m2)
