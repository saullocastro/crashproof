"""Section forces (:mod:`crashproof.explicit.sections`) on a clamped shell strip.

A strip of 8 x 2 elastic 4-node shells (steel, kg mm ms) clamped at x = 0 carries a tip load
ramped smoothly (in-plane: over many axial and in-plane bending periods, quasi-static). Checks:

- a section through the clamped nodes with all their elements gives the reactions of the clamp,
  force and moment, to round-off (the element forces at a fixed node are its reaction);
- a section at mid-span with the elements on the clamped side gives the tip load and its
  moment about the section centre (static equilibrium of the free part, to the inertia left by
  the ramp);
- the impulse rule and the deck parser of ``/SECT``.
"""
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from crashproof.explicit.model import Amplitude, CrashModel, Load, Prescribed  # noqa: E402
from crashproof.explicit.plane_stress import ElasticPlaneStress  # noqa: E402
from crashproof.explicit.sections import Section, attach_sections, detach_sections, impulse  # noqa: E402
from crashproof.explicit.shell4 import Shell4  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402


def strip(nx=8, ny=2, L=40., W=10.):
    xs, ys = np.linspace(0, L, nx + 1), np.linspace(0, W, ny + 1)
    X = np.array([[x, y, 0.] for y in ys for x in xs])
    conn = np.array([[j * (nx + 1) + i, j * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i + 1,
                      (j + 1) * (nx + 1) + i] for j in range(ny) for i in range(nx)])
    return X, conn


def model(P=(1e-3, 0., 2e-5), T=3.0):
    # tip load: tension, out-of-plane bending (not quasi-static within T; the clamp test only)
    X, conn = strip()
    blk = Shell4(conn, 1.0, ElasticPlaneStress(210., 0.3, 7.85e-6), N=5)
    clamp = np.nonzero(X[:, 0] == 0.)[0]
    tip = np.nonzero(X[:, 0] == 40.)[0]
    amp = Amplitude('smooth', T=0.8 * T)
    loads = [Load(nodes=tip, dof=d, value=P[d] / len(tip), amplitude=amp) for d in range(3) if P[d]]
    m = CrashModel(X0=X, rot=np.ones(len(X), bool), blocks=[blk], loads=loads, T=T,
                   prescribed=[Prescribed(nodes=clamp, dofs=(0, 1, 2, 3, 4, 5))])
    return m, blk, X, conn, clamp, tip


def test_clamp_section_equals_reaction():
    r"""A section through the clamped nodes gives the reaction force and moment of the clamp.

    The largest relative difference over 150 increments is below 1e-10. ``detach_sections`` restores
    the ``forces`` method of the block."""
    m, blk, X, conn, clamp, tip = model(T=0.3)
    e_cl = np.nonzero(np.isin(conn, clamp).any(1))[0]
    sec = Section(clamp, [(blk, e_cl)], iframe=13)
    attach_sections(m, [sec])
    s = CrashSolver(m)
    worst = 0.
    for _ in range(150):
        s.step()
        o = sec.after_step(s)
        rf = s.rf[clamp].numpy()
        rm = s.rm[clamp].numpy()
        x = (s.X0 + s.u)[clamp].numpy()
        F = rf.sum(0)
        M = (np.cross(x, rf) + rm).sum(0)
        scale = np.abs(F).max() + 1e-30
        worst = max(worst, np.abs(o['F'] - F).max() / scale,
                    np.abs(o['Mg'] - M).max() / (np.abs(M).max() + 1e-30))
    assert worst < 1e-10
    detach_sections(m)
    assert 'forces' not in blk.__dict__


def test_midspan_section_quasi_static():
    r"""A section at mid-span gives the tip load and its moment about the
    section centre (equilibrium).

    The force agrees to 2e-3 and the moment to 1e-2; the inertia left by the load ramp remains. The
    section axes follow the cut and the strip normal (1e-6), and the normal and shear parts sum to
    the force."""
    # in-plane load (tension and in-plane bending: periods of 0.03 and ~0.2 ms, ramp of 2.4 ms)
    P = np.array([1e-3, 2e-4, 0.])
    m, blk, X, conn, clamp, tip = model(P=tuple(P))
    xc = 20.
    cut = np.nonzero(np.abs(X[:, 0] - xc) < 1e-9)[0]
    side = np.nonzero(X[conn].mean(1)[:, 0] < xc)[0]
    sec = Section(cut, [(blk, side)], frame_nodes=(cut[0], cut[-1], cut[0] + 1), iframe=1)
    attach_sections(m, [sec])
    s = CrashSolver(m)
    s.run()
    o = sec.after_step(s)
    # free part beyond the cut: the section force equals the load, the moment that of the load
    assert np.abs(o['F'] - P).max() < 2e-3 * np.abs(P).max()
    xt = (s.X0 + s.u)[tip].numpy()
    Mt = np.cross(xt - o['C'], P / len(tip)).sum(0)
    assert np.abs(o['Mg'] - Mt).max() < 1e-2 * np.abs(Mt).max()
    # frame: e1 along N1-N2 (the cut, y), e3 normal to the plane N1-N2-N3 (the strip: z)
    assert abs(o['axes'][0] @ np.array([0., 1., 0.]) - 1.) < 1e-6
    assert abs(abs(o['axes'][2] @ np.array([0., 0., 1.])) - 1.) < 1e-6
    assert np.abs(o['FN'] + o['FT'] - o['F']).max() < 1e-18
    assert np.abs(o['M'] - o['axes'] @ o['Mg']).max() < 1e-15


def test_spring_rows_and_impulse():
    """A block adding one row per element (spring ends): rows map to elements one to one"""
    from test_explicit_framework import Spring
    X0 = np.array([[0., 0, 0], [1., 0, 0], [2., 0, 0]])
    v = np.zeros((3, 3))
    v[2, 0] = 1.
    sp = Spring([[0, 1], [1, 2]], 10., 1., 0.05)

    class TwoCalls(Spring):
        def forces(self, s, dt):
            d = s.u[self.c[:, 1]] - s.u[self.c[:, 0]]
            f = self.k * d
            s.fint.index_add_(0, self.c[:, 1], f)
            s.fint.index_add_(0, self.c[:, 0], -f)
            self.eint = 0.5 * self.k * (d ** 2).sum(1)

    sp = TwoCalls([[0, 1], [1, 2]], 10., 1., 0.05)
    m = CrashModel(X0=X0, blocks=[sp], v0=v, prescribed=[Prescribed(nodes=np.array([0]), dofs=(0, 1, 2))],
                   T=0.5)
    sec = Section([1], [(sp, [1])])       # element 1 at node 1: -k (u2 - u1)
    attach_sections(m, [sec])
    s = CrashSolver(m)
    for _ in range(5):
        s.step()
        o = sec.after_step(s)
        assert abs(o['F'][0] + 10. * float(s.u[2, 0] - s.u[1, 0])) < 1e-15
    t, F = sec.series('F')
    tt, I = impulse(t, F)
    assert np.allclose(I[-1], (F * np.diff(np.concatenate(([0.], t)))[:, None]).sum(0))
    tt, I2 = impulse(t, F, rule='next')
    assert I2.shape == (6, 3) and tt[0] == 0.


def test_sect_card_parsing():
    r"""The eight ``/SECT`` cards of the OpenRadioss QA deck ``box1_42`` give the expected frames.

    Section 1 has 14 nodes and 14 elements. The test is skipped without the deck."""
    qa = os.path.expanduser('~/repos/ext/openradioss_qa/runs/CRASH_crashsection_box1_42/BOX1BL_0000.rad')
    if not os.path.exists(qa):
        pytest.skip('QA deck not available')
    import warnings
    from crashproof.explicit.from_radioss import model_from_radioss
    from crashproof.explicit.sections import sections_from_radioss
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m = model_from_radioss(qa, strict=False)
    secs = sections_from_radioss(m)
    assert sorted(secs) == list(range(1, 9))
    assert [secs[k].iframe for k in sorted(secs)] == [0, 1, 2, 3, 10, 11, 12, 13]
    assert len(secs[1].nodes) == 14 and sum(len(e) for _, e in secs[1].elements) == 14
