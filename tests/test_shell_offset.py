r"""Shells whose nodes are not on the mid-surface (``offset``; ``OFFSET`` of ``*SHELL SECTION``)"""
import json
import os
import sys

import numpy as np
import pytest
import torch

from crashproof.explicit.composite import LayeredSection, OrthotropicPlaneStress, Ply
from crashproof.explicit.from_abaqus import model_from_abaqus
from crashproof.explicit.fused_shell import fuse_model
from crashproof.explicit.offset_surface import nodal_shift
from crashproof.explicit.plane_stress import ElasticPlaneStress, J2JohnsonCookPlaneStress, JohnsonCookHardening
from crashproof.explicit.shell3 import Shell3
from crashproof.explicit.shell4 import Shell4, offset_gyration2, section_points, thickness_rule
from crashproof.explicit.shell4fi import Shell4FI
from crashproof.explicit.solver import CrashSolver

E, NU, RHO = 70e6, 0.3, 2.7e-6
HERE = os.path.dirname(os.path.abspath(__file__))


class State(object):
    dev, dtype = torch.device('cpu'), torch.float64


def _block(kind, t, mat, conn, **k):
    k = dict(dict(N=5, ithick=True, drilling=1.), **k)
    return {'S4R': lambda: Shell4(conn, t, mat, **k), 'S3R': lambda: Shell3(conn[:, :3], t, mat, lumping='equal', **k),
            'S4': lambda: Shell4FI(conn, t, mat, drill_model='nodal', dn=0., rotary='scaled', kinematics='s4', **k)}[kind]()


def _setup(kind, t, offset, mat=None, L=10., **k):
    b = _block(kind, t, mat or ElasticPlaneStress(E, NU, RHO), np.array([[0, 1, 2, 3]]), offset=offset, **k)
    s = State()
    s.X0 = torch.tensor(L * np.array([[0., 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]))[:b.conn.shape[1]]
    s.nn = len(s.X0)
    b.setup(s)
    return b, s


def _push(b, s, v, w, dt=1e-9):
    s.u, s.v, s.w, s.fint, s.mint = v * dt, v, w, torch.zeros(s.nn, 3, dtype=s.dtype), torch.zeros(s.nn, 3, dtype=s.dtype)
    b.forces(s, dt)
    return s.fint / dt, s.mint / dt


@pytest.mark.parametrize('rule', ['trapezoid', 'simpson'])
def test_points_of_the_section(rule):
    z, n, m = thickness_rule(5, rule)
    q = section_points(None, 5, rule, 0.5)
    assert q[0][-1] == 0. and np.allclose(q[1], n, atol=0) and abs((q[2] * q[0]).sum() - (1. / 12. + 0.25)) < 1e-14
    assert all(np.array_equal(a, b) for a, b in zip(section_points(None, 5, rule, 0.), (z, n, m)))


@pytest.mark.parametrize('kind', ['S4R', 'S4', 'S3R'])
@pytest.mark.parametrize('layered', [False, True])
def test_stiffness_is_that_of_the_mid_surface(kind, layered):
    r"""Forces of a flat shell for any motion: those of the shell with its nodes on the mid-surface that moves with them as a rigid arm"""
    mat = lambda: LayeredSection([Ply(.5, a, OrthotropicPlaneStress(120e6, 9e6, .3, 5e6, RHO)) for a in (0., 45., 90.)], ref=(1., 0., 0.)) if layered \
        else ElasticPlaneStress(E, NU, RHO)
    t, o = 1.5, 0.5
    a, b = (_setup(kind, t, x, mat(), drilling=0.) for x in (o, 0.))          # the drill stiffness sees the spin of the nodes only
    q = torch.Generator().manual_seed(1)
    v, w = (torch.rand(a[1].nn, 3, dtype=torch.float64, generator=q) - .5 for _ in range(2))
    w[:, 2] = 0.
    d = torch.zeros_like(v)
    d[:, 2] = -o * t
    arm = torch.linalg.cross(w, d)
    if kind != 'S3R':                                        # the hourglass control and the in-plane bending have no coupling
        g = torch.tensor([1., -1., 1., -1.], dtype=torch.float64)
        for x in (v, w, arm):
            x -= 0.25 * g[:, None] * (g @ x)
    f, m = _push(*a, v, w)
    f0, m0 = _push(*b, v + arm, w)
    m0 = m0 + torch.linalg.cross(d, f0)
    assert float((f - f0).abs().max()) < 1e-5 * float(f0.abs().max())
    assert float((m - m0)[:, :2].abs().max()) < 1e-5 * float(m0.abs().max())


@pytest.mark.parametrize('kind', ['S4R', 'S4', 'S3R'])
def test_rotary_inertia(kind):
    r"""The values measured on Abaqus/Explicit 2021 (verif/crash/shell_offset/element.py), side 12.5"""
    one = lambda x: torch.tensor([x], dtype=torch.float64)
    for t, o, r in ((.5, .25, 1077.47392), (.5, .5, 2057.29159), (.5, -.5, 2057.29159), (1.8, .25, 104.16907), (1.8, .5, 179.78928)):
        r0 = 22.78646 if t == .5 else 22.78648
        assert abs(r0 + float(offset_gyration2(o, one(t), one(12.5))) - r) < 2e-5 * r
    b0, b = _setup(kind, 1., 0.)[0], _setup(kind, 1., .5)[0]
    (m0, i0), (m, i) = b0.masses(torch.ones(1, dtype=torch.float64)), b.masses(torch.ones(1, dtype=torch.float64))
    assert torch.equal(m, m0)
    assert torch.allclose((i - i0) / m, offset_gyration2(.5, one(1.), one(10.)), rtol=1e-12)


def _top_frequency(kind, t, o):
    b, s = _setup(kind, t, o)
    m, i = b.masses(torch.ones(1, dtype=torch.float64))
    n = 3 * s.nn
    K = np.zeros((2 * n, 2 * n))
    for k in range(2 * n):
        b, s = _setup(kind, t, o)
        x = torch.zeros(2 * n, dtype=torch.float64)
        x[k] = 1.
        K[:, k] = torch.cat([q.reshape(-1) for q in _push(b, s, x[:n].reshape(-1, 3), x[n:].reshape(-1, 3), 1e-10)]).numpy()
    M = np.repeat(torch.cat((m, i)).numpy(), 3) ** -0.5
    return np.sqrt(np.linalg.eigvalsh(M[:, None] * (K + K.T) / 2. * M)[-1]), b.stable_dt()


@pytest.mark.parametrize('kind', ['S4R', 'S4', 'S3R'])
@pytest.mark.parametrize('t, more', [(.1, 1e-3), (1.5, .005), (4., .03), (10., .05)])
def test_time_step(kind, t, more):
    r"""The step does not depend on the offset, as in Abaqus: the highest frequency of an element hardly does"""
    w0, dt0 = _top_frequency(kind, t, 0.)
    for o in (.1, .5):
        w, dt = _top_frequency(kind, t, o)
        assert torch.equal(dt, dt0) and w < (1. + more) * w0


def test_refused():
    mat = ElasticPlaneStress(E, NU, RHO)
    with pytest.raises(ValueError, match='-0.5 to 0.5'):
        Shell4(np.array([[0, 1, 2, 3]]), 1., mat, offset=.7)
    rate = J2JohnsonCookPlaneStress(E, NU, RHO, JohnsonCookHardening(1e5, 1e5, .5, c=.01, eps_dot0=1., vp=2))
    with pytest.raises(NotImplementedError, match='vp = 2'):
        Shell4(np.array([[0, 1, 2, 3]]), 1., rate, offset=.5)


def test_shift_of_the_nodes():
    X = np.array([[0., 0, 0], [5, 0, 0], [5, 5, 0], [0, 5, 0], [5, 0, 5], [5, 5, 5]])
    d = nodal_shift(X, [(np.array([[0, 1, 2, 3], [1, 4, 5, 2]]), -1.)])
    assert np.allclose(d[[0, 3]], [0, 0, -1.]) and np.allclose(d[[4, 5]], [1., 0, 0]) and np.allclose(d[[1, 2]], [1., 0, -1.])      # a mitre at the corner
    assert not nodal_shift(X, [(np.array([[0, 1, 2, 3]]), 0.)]).any()


def _deck(et='S4R', offset='SPOS', z=1., n=4, extra='', section='', tilt=.03, **k):
    r"""A plate (40 x 40 x 2, its mid-surface 1.2 above a fixed one of R3D4) that falls a little inclined; ``z``: of its nodes above the mid-surface"""
    q = lambda i, j: 1 + i + (n + 1) * j
    L = ['*NODE'] + ['%d, %.12g, %.12g, %.12g' % (q(i, j), 40. * i / n + tilt * z, 40. * j / n, 1.2 + tilt * 40. * i / n + z) for i in range(n + 1) for j in range(n + 1)]
    L += ['%d, %g, %g, 0.' % (901 + i, x, y) for i, (x, y) in enumerate([(-50, -50), (90, -50), (90, 90), (-50, 90)])] + ['999, 0., 0., -9.']
    e = [(q(i, j), q(i + 1, j), q(i + 1, j + 1), q(i, j + 1)) for i in range(n) for j in range(n)]
    e = [f for a in e for f in (a[:3], (a[0], a[2], a[3]))] if et == 'S3R' else e
    L += ['*ELEMENT, TYPE=%s, ELSET=P' % et] + ['%d, %s' % (i + 1, ', '.join(map(str, c))) for i, c in enumerate(e)]
    L += ['*ELEMENT, TYPE=R3D4, ELSET=G', '900, 901, 902, 903, 904', '*RIGID BODY, REF NODE=999, ELSET=G', '*ELEMENT, TYPE=MASS, ELSET=W', '950, 999', '*MASS, ELSET=W', '1.', '*NSET, NSET=PN, GENERATE', '1, %d' % q(n, n)]
    L += ['*SHELL SECTION, ELSET=P, MATERIAL=M%s%s' % (', OFFSET=%s' % offset if offset else '', section), '2., 5', '*MATERIAL, NAME=M', '*DENSITY', '2.7e-6', '*ELASTIC', '7e7, 0.3',
          '*PLASTIC', '2e5, 0.', '3e5, 0.2', '*BOUNDARY', '999, 1, 6', '*INITIAL CONDITIONS, TYPE=VELOCITY', 'PN, 3, -5000.', 'PN, 1, 1000.', extra]
    return '\n'.join([x for x in L if x] + ['*STEP, NLGEOM=YES', '*DYNAMIC, EXPLICIT', ', 2e-4', '*CONTACT', '*CONTACT INCLUSIONS, ALL EXTERIOR', '*END STEP', ''])


def _read(tmp_path, text, **k):
    p = tmp_path / 'a.inp'
    p.write_text(text)
    return model_from_abaqus(str(p), **k)


@pytest.mark.parametrize('et', ['S4R', 'S4', 'S3R'])
def test_compiled_equals_torch(tmp_path, et):
    from crashproof.explicit.fused_contact import fuse_contacts
    out = []
    for fuse in (False, True):
        m = _read(tmp_path, _deck(et))
        if fuse:
            fuse_model(m)
            fuse_contacts(m)
            assert all(type(c).__name__.startswith('Fused') for c in m.contacts) and type(m.blocks[0]).__name__.startswith('Fused')
        s = CrashSolver(m, device_time=False)
        for _ in range(60):
            s.step()
        out.append((s.u.clone(), s.th.clone(), dict(s.E)))
    (u, th, e), (u1, th1, e1) = out
    assert e['ALLCT'] != 0. and float((u - u1).abs().max()) < 1e-9 * float(u.abs().max()) and float((th - th1).abs().max()) < 1e-8 * float(th.abs().max())


def test_landing_as_the_mid_surface(tmp_path):
    r"""A plate with its nodes on the top face lands as one with its nodes on the mid-surface; with the small rotary inertia of both"""
    out = []
    for o, z in ((None, 0.), ('SPOS', 1.), ('SNEG', -1.)):
        m = _read(tmp_path, _deck('S4', o, z))
        assert (getattr(m, 'contact_shift', None) is None) == (o is None)
        s = CrashSolver(m)
        for b in m.blocks:                                      # the large rotary inertia of Abaqus taken away
            if getattr(b, 'offset', 0.):
                i = b.masses(torch.ones(b.ne, dtype=torch.float64))[1]
                b.offset, o1 = 0., b.offset
                s.Ir += b.masses(torch.ones(b.ne, dtype=torch.float64))[1] - i
                b.offset = o1
        gone = []
        while s.t < 2e-4 * (1. - 1e-9):
            s.step()
            gone.append(float(s.fcont[:25, 2].sum()))
        e = s.E
        out.append((float((s.mass[:25] * s.v[:25, 2]).sum()), max(gone), e['ALLKE'], float(s.fcont.abs().max())))
    for q in out[1:]:
        assert abs(q[0] - out[0][0]) < .03 * 43.2 and abs(q[1] - out[0][1]) < .05 * out[0][1] and abs(q[2] - out[0][2]) < .03 * 108000.    # start


def test_device_time_mode_and_restart(tmp_path):
    from crashproof.explicit.contact import Type25
    from crashproof.explicit.fused_contact import fuse_contacts
    from crashproof.explicit.fused_rigid import fuse_rigid
    from crashproof.explicit.restart import load_restart, save_restart

    def solver(**k):
        m = _read(tmp_path, _deck())
        q = next(c for c in m.contacts if isinstance(c, Type25))
        m.contacts = [Type25(q.surf1, q.surf2, fric=.2)]          # the contact of the reader needs the increment on the host
        fuse_model(m), fuse_contacts(m), fuse_rigid(m)
        return CrashSolver(m, **k)
    a, b, c = solver(device_time=False), solver(device_time=True), solver(device_time=False)
    for i in range(60):
        if i == 40:
            save_restart(a, str(tmp_path / 'r.pt'))
        a.step(), b.step()
    load_restart(c, str(tmp_path / 'r.pt'))
    for _ in range(20):
        c.step()
    top = float(a.u.abs().max())
    assert float((a.u - b.u).abs().max()) < 1e-9 * top and torch.equal(a.u, c.u) and torch.equal(a.contact_shift, c.contact_shift)


def test_reader(tmp_path):
    for name, o in (('SPOS', .5), ('SNEG', -.5), ('0.25', .25), ('SMID', 0.), (None, 0.)):
        m = _read(tmp_path, _deck(offset=name))
        assert m.blocks[0].offset == o and (getattr(m, 'contact_shift', None) is None) == (o == 0.)
    for et, cls in (('S4', 'Shell4FI'), ('S3R', 'Shell3')):
        assert [(type(b).__name__, b.offset) for b in _read(tmp_path, _deck(et)).blocks] == [(cls, .5)]
    for text, k, msg in ((_deck(offset='0.8'), {}, 'only offsets from -0.5 to 0.5'), (_deck(offset='DIST'), {}, 'distribution'),
                         (_deck('S4'), dict(s4='qeph'), 'ShellQEPH has no offset'),
                         (_deck(extra='*SURFACE, NAME=A\nP, SPOS\n*SURFACE, TYPE=NODE, NAME=B\n901\n*TIE, NAME=T\nB, A'), {}, 'tie on shells with an OFFSET'),
                         (_deck(extra='*NODE\n801, 0., 0., 9.\n802, 10., 0., 9.\n803, 10., 10., 9.\n804, 0., 10., 9.\n*ELEMENT, TYPE=C3D8R, ELSET=S\n'
                                      '800, 1, 2, 7, 6, 801, 802, 803, 804\n*SOLID SECTION, ELSET=S, MATERIAL=M'), {}, 'shares nodes with shells')):
        with pytest.raises(NotImplementedError, match=msg):
            _read(tmp_path, text, **k)


def test_same_bits_without_offset(tmp_path):
    a, b = (_read(tmp_path, _deck(offset=o)) for o in (None, '0.'))
    for m in (a, b):
        fuse_model(m)
    s, r = CrashSolver(a), CrashSolver(b)
    assert s._surface is None and r._surface is None
    for _ in range(40):
        s.step(), r.step()
    assert torch.equal(s.u, r.u)


def test_not_covered(tmp_path):
    from crashproof.explicit import batch_models, distributed
    m = _read(tmp_path, _deck())
    assert any('contact_shift' in q for q in distributed.why_not(m)) and any('contact_shift' in q for q in batch_models.why_not([m]))
    assert not any('contact_shift' in q for q in distributed.why_not(_read(tmp_path, _deck(offset=None))))
