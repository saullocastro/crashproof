r"""Kinematics of the S4 of Abaqus/Explicit (``Shell4FI(kinematics='s4')``) against stored values of Abaqus 2021 (``verif/crash/shell_s4``), and the lumping of S3R"""
import json
import os
import sys
import warnings

import numpy as np
import pytest
import torch

VERIF = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'verif', 'crash')
sys.path[:0] = [os.path.join(VERIF, 'shell_s4'), os.path.join(VERIF, 'shell_viscosity')]
import given_motion  # noqa: E402
import triangle  # noqa: E402


@pytest.fixture(scope='module')
def runs():
    with open(os.path.join(VERIF, 'shell_s4', 'measured.json')) as f:
        ref = json.load(f)
    at = ref['increments']
    return ref['cases'], given_motion.run(at), given_motion.run(at, kinematics='qbat', shear_field='centre')


#: largest error of forces, moments, stresses, plastic strain; the rest of plane bending is of second order in the strain, that of spin and shear half an increment
LIMITS = dict(stretch=(4e-5, 1e-5, 1e-5, 1e-5), biaxial=(1e-4, 1e-5, 1e-5, 1e-5), shear=(1e-4, 1e-4, 1e-4, 1e-5), plane_bending=(4e-3, 1e-5, 1e-5, 1e-5), bending=(1e-5, 1e-5, 1e-5, 1e-5),
              twist=(2e-3, 4e-4, 5e-4, 5e-4), transverse_shear=(1e-5, 1e-5, 1e-5, 1e-5), drill=(1e-5, 1e-5, 1e-5, 1e-5), large_stretch=(1e-3, 1e-5, 1e-5, 1e-5), large_compression=(1e-3, 1e-5, 1e-5, 1e-5),
              stretch_shear=(1e-3, 1e-4, 2e-5, 1e-5), stretch_bending=(1e-3, 4e-4, 3e-4, 5e-5), cyclic=(3e-4, 1e-5, 2e-5, 1e-5), skew_plane_bending=(3e-3, 1e-4, 1e-4, 1e-4),
              warped_bending=(1e-5, 1e-5, 1e-5, 1e-5), warped_twist=(1e-2, 2e-3, 5e-3, 5e-3))


@pytest.mark.parametrize('material', ['e', 'p'])
@pytest.mark.parametrize('name', list(LIMITS))
def test_given_motion(runs, name, material):
    k = [n + m for n, _, _, m in given_motion.elements()].index(name + material)
    r = {n: np.array(v) for n, v in runs[0][name + '_' + material].items()}
    e = given_motion.errors(runs[1][k], r)
    assert all(a <= b for a, b in zip(e, LIMITS[name])), e


def test_former_kinematics_lock_in_plane_bending(runs):
    r"""Without the enhancement 1/(1 - nu^2) = 1.12 times the force"""
    k = [n + m for n, _, _, m in given_motion.elements()].index('plane_bendinge')
    assert given_motion.errors(runs[2][k], {n: np.array(v) for n, v in runs[0]['plane_bending_e'].items()})[0] > .1


def test_patches_of_two_by_two():
    r"""Four elements that share nodes, one node moved in the plane, one corner out of it: forces within 2 % and stresses within 1.6 % of Abaqus, twist is the worst; the former
    element has 7 to 33 % in twist and in-plane bending. Normals at common nodes are not averaged: the error of the warped patch is not larger than that of the flat one"""
    import patch
    with open(os.path.join(VERIF, 'shell_s4', 'patch_measured.json')) as f:
        ref = json.load(f)
    new, old = patch.run(ref['increments']), patch.run(ref['increments'], kinematics='qbat', shear_field='centre')
    for (n, _, _, m), a, b in zip(patch.patches(), new, old):
        r = {k: np.array(v) for k, v in ref['cases'][n + '_' + m].items()}
        e, twist = patch.errors(a, r), n.endswith('twist')
        assert e[0] < (.02 if twist else .005) and e[2] < (.016 if twist else .0025) and e[1] < .08, (n, m, e)
        if twist or n.endswith('plane_bending'):
            assert patch.errors(b, r)[0] > .07 and patch.errors(b, r)[2] > .1


def _element(X, **options):
    from crashproof.explicit.plane_stress import ElasticPlaneStress
    from crashproof.explicit.shell4fi import Shell4FI
    s = type('S', (), {})()
    s.dev, s.dtype, s.nn, s.X0 = torch.device('cpu'), torch.float64, 4, torch.as_tensor(X)
    b = Shell4FI(np.arange(4)[None], 1.8, ElasticPlaneStress(73e6, .33, 2.78e-6), dn=0., kinematics='s4', **options)
    b.setup(s)
    return b, s


def _rigid(n):
    r"""Largest force after a rotation by 1.1 rad in n increments, over E t L"""
    X = given_motion.SKEW + np.array([[0., 0., 2.], [0., 0., -2.], [0., 0., 2.], [0., 0., -2.]])
    b, s = _element(X)
    w = np.array([.6, -.8, .5])
    a = np.linalg.norm(w) / n
    k = w / np.linalg.norm(w)
    K = np.array([[0., -k[2], k[1]], [k[2], 0., -k[0]], [-k[1], k[0], 0.]])
    rot = lambda q: np.eye(3) + np.sin(q) * K + (1. - np.cos(q)) * K @ K
    x = X
    for i in range(1, n + 1):
        y = X @ rot(a * i).T
        s.u, s.v, s.w = torch.as_tensor(y - X), torch.as_tensor(y - x), torch.as_tensor(np.tile(w / n, (4, 1)))
        s.fint, s.mint, x = torch.zeros(4, 3, dtype=torch.float64), torch.zeros(4, 3, dtype=torch.float64), y
        b.forces(s, 1.)
    return float(s.fint.abs().max()) / (73e6 * 1.8 * 12.5)


def test_a_rigid_rotation_of_a_warped_element_gives_no_force():
    r"""What is left is of the order of the increment: halved with twice as many"""
    a, b = _rigid(400), _rigid(800)
    assert b < 1e-5 and a / b == pytest.approx(2., rel=.05)


def test_forces_are_the_gradient_of_the_work():
    r"""Elastic and very small velocities on a skew, warped element: the stiffness is symmetric and gives no force for a rigid motion"""
    X = given_motion.SKEW + np.array([[0., 0., 1.], [0., 0., -1.], [0., 0., 1.], [0., 0., -1.]])
    K = np.zeros((24, 24))
    for i in range(24):
        b, s = _element(X)
        q = np.zeros((4, 6))
        q[i // 6, i % 6] = 1.
        s.v, s.w, s.fint, s.mint = torch.as_tensor(q[:, :3]), torch.as_tensor(q[:, 3:]), torch.zeros(4, 3, dtype=torch.float64), torch.zeros(4, 3, dtype=torch.float64)
        s.u = s.v * 1e-8
        b.forces(s, 1e-8)
        K[:, i] = torch.cat((s.fint, s.mint), 1).reshape(-1).numpy()
    assert np.abs(K - K.T).max() < 1e-6 * np.abs(K).max()
    r = np.zeros((4, 6))
    r[:, 3:] = [.3, -.2, .5]
    r[:, :3] = np.cross(r[0, 3:], X)
    assert np.abs(K @ r.reshape(-1)).max() < 1e-6 * np.abs(K).max() * np.abs(r).max()


def test_options():
    with pytest.raises(ValueError):
        _element(given_motion.SQUARE, drilling=1.)
    with pytest.raises(ValueError):
        given_motion.run([1], kinematics='s8')


def test_compiled_is_torch():
    r"""The folding column, 120 increments, both instances of the kernel: state to round-off"""
    import column
    from crashproof.explicit.from_abaqus import model_from_abaqus
    from crashproof.explicit.fused_shell import fuse_model
    from crashproof.explicit.solver import CrashSolver
    import tempfile
    out = []
    for isa in (None, 'default', 'scalar'):
        with tempfile.TemporaryDirectory() as d, warnings.catch_warnings():
            warnings.simplefilter('ignore')
            with open(os.path.join(d, 'c.inp'), 'w') as f:
                f.write('\n'.join(column.deck('plastic')) + '\n')
            m = model_from_abaqus(f.name)
        assert m.blocks[0].kinematics == 's4'
        if isa:
            fuse_model(m)
        s, b = CrashSolver(m), m.blocks[0]
        if isa == 'scalar':
            b.isa = isa
        for _ in range(120):
            s.step()
        out.append([x.clone() for x in (s.u, s.v, b.sig, b.sv, b.eint, b.s4, b.thk, b.Qg)])
    for o in out[1:]:
        for x, y in zip(o, out[0]):
            assert float((x - y).abs().max()) < 1e-9 * float(y.abs().max())


def test_mass_of_s3r(tmp_path):
    r"""A third at each node, as Abaqus for five shapes; the rotary inertia of Shell3 differs, the observed law is in ``triangle.py``"""
    from crashproof.explicit.from_abaqus import model_from_abaqus
    from crashproof.explicit.shell3 import Shell3
    for n, (m, r) in triangle.OBSERVED.items():
        assert triangle.crashproof('equal')[n][0] == pytest.approx(m, rel=1e-12)
        assert triangle.observed_law(*triangle.SHAPES[n]) == pytest.approx(r, rel=1e-5)
    deck = triangle.deck().split('\n')
    i = [k for k, x in enumerate(deck) if x.startswith('*INITIAL')][0], [k for k, x in enumerate(deck) if x.startswith('*STEP')][0]
    f = tmp_path / 'triangle.inp'
    f.write_text('\n'.join(deck[:i[0]] + deck[i[1]:]))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        blocks = model_from_abaqus(str(f)).blocks
    assert all(type(b) is Shell3 and b.lumping == 'equal' for b in blocks)
    assert Shell3(np.array([[0, 1, 2]]), 1., blocks[0].material).lumping == 'angle'
