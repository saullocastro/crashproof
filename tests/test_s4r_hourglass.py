r"""Hourglass control, transverse shear and rotary inertia of S4R (``crashproof.explicit.s4r_hourglass``) against numbers of Abaqus/Explicit 2021"""
import os
import sys
import warnings

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'verif', 'crash', 'shell_s4r'))
import element  # noqa: E402
import flow  # noqa: E402
import spin  # noqa: E402
import vibration  # noqa: E402
from crashproof.explicit import s4r_hourglass  # noqa: E402
from crashproof.explicit.composite import LayeredSection, OrthotropicPlaneStress, Ply  # noqa: E402
from crashproof.explicit.from_abaqus import model_from_abaqus  # noqa: E402
from crashproof.explicit.fused_shell import fuse_model  # noqa: E402
from crashproof.explicit.model import CrashModel  # noqa: E402
from crashproof.explicit.plane_stress import ElasticPlaneStress, J2JohnsonCookPlaneStress, JohnsonCookHardening  # noqa: E402
from crashproof.explicit.restart import load_restart, save_restart  # noqa: E402
from crashproof.explicit.shell4 import Shell4  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402

DEVICES = ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(not torch.cuda.is_available(), reason='no CUDA device'))]
S4R = dict(hourglass='abaqus', rotary='scaled')
#: generalised stiffness of Abaqus 1, 9 and 99 us after a ramp of 1 us (increments of 0.2 us): shape, pattern of ``element.py``
MEASURED = {('square', 'hgx'): (7.9687e8, 7.4182e8, 3.4953e8), ('square', 'rhgy'): (3.1875e7, 2.9673e7, 1.3981e7), ('square', 'warp'): (2.238e9,) * 3,
            ('square', 'crop'): (8.952e6,) * 3, ('square', 'butterfly'): (2.3457e9,) * 3, ('square', 'shear'): (6.714e9,) * 3, ('square', 'twist'): (1.0769e8,) * 3,
            ('long', 'hgy'): (1.9922e9, 1.8545e9, 8.7383e8), ('long', 'rhgx'): (3.9844e7, 3.7091e7, 1.7477e7), ('long', 'crop'): (7.3621e8,) * 3,
            ('skew', 'hgx'): (7.9687e8, 7.4182e8, 3.4953e8), ('skew', 'warp'): (2.2391e9,) * 3, ('skew', 'crop'): (7.3019e7,) * 3,
            ('trap', 'hgx'): (1.2232e9, 1.1387e9, 5.3653e8), ('trap', 'rhgx'): (3.6243e7, 3.3739e7, 1.5897e7), ('trap', 'warp'): (2.8083e9,) * 3}


def test_forces_of_single_elements_of_abaqus():
    r"""Patterns of four shapes; the control that relaxes within 1.1e-3 (half an increment of its age), the elastic shear within 2e-4"""
    k = list(MEASURED)
    X = np.array([element.SHAPES[s] for s, _ in k], float)
    P = np.array([element.pattern(m, .5 * np.sqrt(element.area(x))) for (_, m), x in zip(k, X)])
    V = [P * element.SIZE / element.RAMP] * 5 + [0. * P] * 495
    F = np.einsum('teai,eai->et', element.drive(X, [1.] * len(k), ElasticPlaneStress(*element.STEEL), V, element.DT), P) / element.SIZE
    for key, q in zip(k, F):
        want = np.array(MEASURED[key])
        assert q[[9, 49, 499]] == pytest.approx(want, rel=2e-4 if want[0] == want[-1] else 1.1e-3), key


def test_factor_during_plastic_flow(monkeypatch):
    r"""The stiffness in flow: increments 1, 2, 3, 5, 15, 16, 18, 20 of the hourglass motion in Abaqus"""
    at = [0, 1, 2, 4, 14, 15, 17, 19]
    C = {('g12', .3, 5, (1., 1., 1.)): [.3002, .3004, .3002, .3005, .3007, .3006, .3006, .3009], ('k11', .2, 5, (1., 1., 1.)): [.3333] * 8, ('k11', .2, 9, (1., 1., 1.)): [.2667] * 8,
         ('g12', .02, 5, (1., 1., 1.)): [.1002, .0999, .1002, .1002, .1002, .1002, .1002, .1002],
         ('g12', 0., 5, (1., 0., 0.)): [.5504, .7756, .8882, .9727, 1.0008, 1.0008, 1.0008, 1.0008],
         ('e11', 0., 5, (0., .1, .1)): [1., .9999, .9999, .9998, .8958, .6709, .3292, .1789], ('k11', 0., 5, (0., .1, .1)): [1., 1., 1., 1., .9822, .9447, .8880, .8631]}
    monkeypatch.setattr(flow, 'CASES', list(C))
    for (c, want), got in zip(C.items(), flow.ours()):
        assert got[at] == pytest.approx(np.array(want), abs=6e-4), c


def _sheet(mat, compiled=False, device='cpu', n=5, speed=2., **k):
    g = np.random.default_rng(1)
    X = np.array([(i * 10., j * 10., 0.) for j in range(n) for i in range(n)]) + g.normal(size=(n * n, 3)) * [1., 1., .8]
    C = [(a, a + 1, a + n + 1, a + n) for j in range(n - 1) for a in range(j * n, j * n + n - 1)]
    b = Shell4(C, 1., mat, drilling=1., ithick=True, **k)
    b.b_lin = .06
    M = CrashModel(X0=X, rot=np.ones(len(X), bool), blocks=[b], T=1e3)
    if compiled:
        fuse_model(M)
    s = CrashSolver(M, device=device)
    s.v[:] = torch.as_tensor(g.normal(size=(n * n, 3)) * speed).to(s.v)
    s.w[:] = torch.as_tensor(g.normal(size=(n * n, 3)) * speed / 50.).to(s.w)
    return s


def _plies():
    m = OrthotropicPlaneStress(140., 9., .3, 5., 1.6e-6, 4., 3.)
    return LayeredSection([Ply(.5, a, m, npt=3) for a in (0., 45.)])


MATERIALS = dict(elastic=lambda: ElasticPlaneStress(210., .3, 7.8e-6), j2=lambda: J2JohnsonCookPlaneStress(210., .3, 7.8e-6, JohnsonCookHardening(.3, .5, .5)), plies=_plies)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('mat', list(MATERIALS))
def test_compiled_equals_torch(mat, device):
    k = dict(S4R, ishell=4, speed=20. if mat == 'j2' else 2.)
    a, b = _sheet(MATERIALS[mat](), **k), _sheet(MATERIALS[mat](), True, device, **k)
    for _ in range(200):
        a.step()
        b.step()
    for q in ('u', 'w'):
        x, y = getattr(a, q), getattr(b, q).cpu()
        assert float((x - y).abs().max() / x.abs().max()) < 1e-11
    x, y = a.model.blocks[0].hga, b.model.blocks[0].hga.cpu()
    assert float((x - y).abs().max() / x.abs().max()) < 1e-10
    assert (float(x[:, 11].min()) < .99) == (mat == 'j2')
    e = a.E
    assert e['ALLKE'] + e['ALLIE'] == pytest.approx(b.E['ALLKE'] + b.E['ALLIE'], rel=1e-10)


@pytest.mark.parametrize('compiled', [False, True])
def test_warped_element_spins_freely(compiled, monkeypatch):
    r"""Half a turn of warped elements: internal energy below 2e-4 of the kinetic one, as in Abaqus; the element without the correction takes up a tenth"""
    monkeypatch.setattr(spin, 'CASES', [(s, 2., a) for s in spin.SHAPES for a in ((1., 0., 0.), (0., 1., 0.))])
    KE, E = spin.ours(compiled=compiled, ishell=4, **S4R)
    assert (E.max(0) < 2e-4 * KE).all()
    if not compiled:
        KE, E = spin.ours()
        assert (E.max(0) > .05 * KE).all()


def test_energy_balance():
    s = _sheet(MATERIALS['elastic'](), ishell=4, **S4R)
    e0 = .5 * float((s.mass[:, None] * s.v ** 2).sum() + (s.Ir[:, None] * s.w ** 2).sum())
    for _ in range(600):
        s.step()
    e = s.E
    assert e['ALLKE'] + e['ALLIE'] == pytest.approx(e0, rel=2e-2)
    assert e['ALLHG'] > 0. and all(float(x) >= 0. for x in s.model.blocks[0].ehg)


def test_modulus_of_plies():
    r"""Mean of (Q11 + Q22 - 2 Q12)/4 in the axes of each ply, whatever its angle; G of a metal"""
    q = 1. / (1. - .3 * .3 * 9. / 140.)
    assert s4r_hourglass.hourglass_modulus(_plies()) == pytest.approx(.25 * q * (140. + 9. - 2. * .3 * 9.), rel=1e-12)
    assert s4r_hourglass.hourglass_modulus(MATERIALS['elastic']()) == pytest.approx(210. / 2.6, rel=1e-12)


def _deck(tmp_path, kind):
    p = tmp_path / 'job.inp'
    p.write_text(vibration.deck(spin=False).replace('TYPE=S4R', 'TYPE=' + kind))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return model_from_abaqus(str(p))


def test_reader_gives_it_to_s4r_only(tmp_path):
    for kind, want in (('S4R', ('abaqus', 'scaled', 4)), ('S4RS', ('radioss', 'area', 1))):
        assert {(b.hourglass, b.rotary, b.ishell) for b in _deck(tmp_path, kind).blocks} == {want}
    b = Shell4([(0, 1, 2, 3)], 1., MATERIALS['elastic']())
    assert (b.hourglass, b.rotary) == ('radioss', 'area')                       # models made by hand, and the Radioss reader, which does not set them
    with pytest.raises(ValueError):
        Shell4([(0, 1, 2, 3)], 1., MATERIALS['elastic'](), hourglass='other')


def test_vibration_after_a_hit(monkeypatch):
    r"""Shares of the energy put in that still vibrate between 5 and 10 ms; Abaqus 0.0003, 0.0002, 0.357; before 0.162, 0.984, 0.375"""
    p = {k: v for k, v in vibration.parts().items() if k in ('hgx', 'rhg', 'strip', 'plate')}                 # the strip sets the increment: alone, a free square is not stable at its own
    monkeypatch.setattr(vibration, 'parts', lambda: p)
    _, V, _, _ = vibration.run(compiled=True)
    left = {}
    p.pop('strip')
    for n, (X, C, V0, t) in p.items():
        a = (X[C[0][1]] - X[C[0][0]])[0]
        m = vibration.ALU[2] * t * a * a / 4.
        J = m * (a * a / 12. + t * t / 12. * (16. + (.75 * a * a / t ** 2) ** 4) ** .25)
        left[n] = vibration.split(V[n][len(V[n]) // 2:], C, m, J)['all'].mean() / vibration.split(V0[None], C, m, J)['all'][0]
    assert left['hgx'] < 2e-3 and left['rhg'] < 2e-3
    assert left['plate'] == pytest.approx(.357, abs=.012)


@pytest.mark.parametrize('compiled', [False, True])
def test_restart_keeps_every_bit(tmp_path, compiled):
    a = _sheet(MATERIALS['j2'](), compiled, **S4R)
    for _ in range(60):
        a.step()
    save_restart(a, str(tmp_path / 'r'))
    for _ in range(40):
        a.step()
    b = _sheet(MATERIALS['j2'](), compiled, **S4R)
    load_restart(b, str(tmp_path / 'r'))
    for _ in range(40):
        b.step()
    assert torch.equal(a.u, b.u) and torch.equal(a.model.blocks[0].hga, b.model.blocks[0].hga)
