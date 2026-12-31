r"""Compiled tied interface (:mod:`crashproof.explicit.fused_tied`, ``FusedTiedType2``)

The compiled interface is run in lockstep with the torch :class:`~crashproof.explicit.tied.TiedType2`
on the same model; every increment the nodal state (``u``, ``v``, ``w``, ``a``, ``wdot``, masses,
rotary inertias, reactions) and the energies agree to round-off, and at the end the interface
force and impulses:

- free shell lap joint with smooth initial velocities and spins (rotational coupling), and with
  ``Spotflag`` 4;
- main nodes in prescribed rigid rotation (quadrilateral and triangle segment, offsets above and
  below), and the static pull with loads on the secondary node (reactions of prescribed main
  dofs, moments);
- the tied-skin impact with compiled Hex8R/Shell4 blocks and a compiled TYPE25 contact in the
  device-time mode on the CPU (the mode needs every hook compiled) against the torch model in
  the default mode;
- the tie of an Abaqus ``*TIE`` deck and of an OpenRadioss ``/INTER/TYPE2`` deck;
- an interface with ``rupture`` stays in torch with its reason, and keeps the model out of the
  device-time mode.

On CUDA (skipped without a GPU): the lap joint and the tied-skin impact (device-time mode and CUDA
graphs, reproducible sums) against the torch model on the CPU.
"""
import math
import os
import sys
import warnings

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from crashproof.explicit.model import CrashModel, Load, Prescribed  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402
from crashproof.explicit.tied import TiedType2, TieRupture  # noqa: E402

ft = pytest.importorskip('crashproof.explicit.fused_tied')

from test_tied import PointMasses, _RotAmp, _free_lap  # noqa: E402
from test_contact_masses_tied import tied_model  # noqa: E402

CUDA = torch.cuda.is_available()


@pytest.fixture(autouse=True)
def _f64():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def _fuse_tie(m):
    n = ft.fuse_ties(m, strict=True)
    assert n == sum(type(r).__name__ == 'FusedTiedType2' for r in m.rigid) and n >= 1
    return m


def _solver(m, **kw):
    return CrashSolver(m, **kw)


def _close(a, b, rel, what, scale=0.):
    a = a.detach().cpu().double()
    b = b.detach().cpu().double()
    sc = max(float(b.abs().max()) if b.numel() else 1., scale, 1e-300)
    err = float((a - b).abs().max()) / sc if b.numel() else 0.
    assert err <= rel, '%s: relative difference %.3g > %.3g' % (what, err, rel)
    return err


STATE = ('u', 'v', 'w', 'a', 'wdot', 'mass', 'Ir', 'rf', 'rm')


ACC = ('a', 'wdot', 'rf', 'rm')


def _lockstep(make, n, rel=1e-12, fuse=_fuse_tie, kw_t=None, kw_f=None, start_acc=0):
    r"""Run the torch model and the fused one ``n`` increments in lockstep; return the solvers and
    the largest relative difference of the state (relative to the largest magnitude of the
    quantity so far; accelerations and reactions from increment ``start_acc`` on: before an
    impact they are round-off noise of a body at rest or in rigid motion)"""
    mt, mf = make(), fuse(make())
    st, sf = _solver(mt, **(kw_t or {})), _solver(mf, **(kw_f or {}))
    worst = 0.
    peak = dict.fromkeys(STATE, 0.)
    for k in range(n):
        if st.t >= mt.T * (1 - 1e-12):
            break
        st.step()
        sf.step()
        for name in STATE:
            b = getattr(st, name)
            peak[name] = max(peak[name], float(b.abs().max()) if b.numel() else 0.)
            if name in ACC and k < start_acc:
                continue
            worst = max(worst, _close(getattr(sf, name), b, rel, '%s at increment %d' % (name, k), peak[name]))
        # energies against the energy scale so far (largest of |ALLKE|, |ALLIE|, |ALLWK|)
        es = max(abs(st.E[q]) for q in ('ALLKE', 'ALLIE', 'ALLWK'))
        peak['E'] = max(peak.get('E', 0.), es)
        for q in ('ALLKE', 'ALLIE', 'ALLWK'):
            et, ef = st.E[q], sf.E[q]
            assert abs(ef - et) <= rel * peak['E'] + 1e-300, (q, k, et, ef)
    return st, sf, worst


def _ties(s):
    return [r for r in s.model.rigid if isinstance(r, TiedType2)]


def _check_outputs(st, sf, rel=1e-11):
    for tt, tf in zip(_ties(st), _ties(sf)):
        assert type(tf).__name__ == 'FusedTiedType2' and type(tt) is TiedType2
        # the force is a sum of secondary forces that may cancel: scale by the sum of magnitudes
        sc = max(np.abs(tt.force).max(), float(tt.fsec.abs().sum(0).max()), 1e-300)
        assert np.abs(tf.force - tt.force).max() <= rel * sc
        sc = max(np.abs(tt.impulse).max(), 1e-300)
        assert np.abs(tf.impulse - tt.impulse).max() <= rel * sc
        _close(tf.fsec, tt.fsec, rel, 'fsec')
        _close(tf.msec, tt.msec, rel, 'msec')


def _lap_vw(X):
    v0 = np.zeros_like(X)
    v0[:, 2] = np.sin(np.pi * X[:, 0] / 35.)
    v0[:, 0] = 0.3 * np.cos(np.pi * X[:, 1] / 10)
    w0 = np.zeros_like(X)
    w0[:, 1] = -np.pi / 35 * np.cos(np.pi * X[:, 0] / 35.)
    return v0, w0


def _lap(spotflag=0):
    m, _ = _free_lap(T=0.05, spotflag=spotflag)
    v0, w0 = _lap_vw(m.X0)
    m, _ = _free_lap(v0=v0, w0=w0, T=0.05, spotflag=spotflag)
    return m


@pytest.mark.parametrize('spotflag', [0, 4])
def test_lap_joint_lockstep(spotflag):
    r"""Free shell lap joint, compiled tie against torch in lockstep, with and
    without tied rotations.

    Nodal state and energies agree to 1e-12 (relative, round-off) at every increment, the interface
    forces and impulses to 1e-11 at the end."""
    st, sf, worst = _lockstep(lambda: _lap(spotflag), 400)
    assert st.E['ALLIE'] > 0. and st.inc > 50
    assert sf.model.rigid[0].rotc == (spotflag == 0)
    _check_outputs(st, sf)


@pytest.mark.parametrize('spotflag', [0, 4])
def test_follow_acceleration(spotflag):
    r"""The compiled second interpolation of the accelerations against the torch one, for random accelerations of the main nodes"""
    s = _solver(_fuse_tie(_lap(spotflag)))
    for _ in range(20):
        s.step()
    r = _ties(s)[0]
    g = torch.Generator().manual_seed(1)
    a, wd = (torch.randn(s.nn, 3, generator=g, dtype=torch.float64) for _ in range(2))
    b, wb = a.clone(), wd.clone()
    r.follow_acceleration(s, a, wd)
    TiedType2.follow_acceleration(r, s, b, wb)
    assert _close(a, b, 1e-14, 'a') < 1e-14 and _close(wd, wb, 1e-14, 'wdot') < 1e-14
    assert not torch.equal(b, torch.randn(s.nn, 3, generator=torch.Generator().manual_seed(1), dtype=torch.float64))


def _spin():
    Xn = np.array([[0, 0, 0], [2, 0, 0], [2, 2, 0], [0, 2, 0], [0.5, 1.5, 0.4], [3, 1, 0], [3, 1, 0.]])
    Xn[6] = [2.3, 1.1, -0.3]
    n = len(Xn)
    c, om = np.array([1., -0.5, 0.]), 3.
    pres = [Prescribed(np.array([j]), (k,), 'displacement', 1., _RotAmp(Xn[j], c, om, k))
            for j in (0, 1, 2, 3, 5) for k in range(3)]
    pres.append(Prescribed(np.array([0, 1, 2, 3, 5]), (5,), 'displacement', 1., lambda t: om * t))
    tie = TiedType2([4, 6], [[0, 1, 2, 3], [1, 5, 2, 2]], dsearch=1.)
    return CrashModel(X0=Xn, rot=np.ones(n, bool), blocks=[PointMasses(np.full(n, 0.1), np.full(n, 0.01), 1e-2)],
                      rigid=[tie], prescribed=pres, T=1.)


def test_prescribed_spin_lockstep():
    r"""Main nodes in prescribed rigid rotation, compiled tie against torch over 100 increments.

    State and energies agree to 1e-12 (relative), the interface forces and impulses to 1e-11."""
    st, sf, worst = _lockstep(_spin, 100)
    assert st.inc == 100 and float(st.rf.abs().max()) > 0.
    _check_outputs(st, sf)


def _pull():
    Xn = np.array([[0, 0, 0], [2, 0, 0], [2, 2, 0], [0, 2, 0], [0.5, 1.5, 0.4]])
    n = len(Xn)
    f = np.array([0.3, -0.2, 0.5])
    mo = np.array([0.05, 0.02, -0.01])
    loads = [Load(np.array([4]), k, f[k]) for k in range(3)] + [Load(np.array([4]), 3 + k, mo[k]) for k in range(3)]
    return CrashModel(X0=Xn, rot=np.ones(n, bool), blocks=[PointMasses(np.full(n, 0.1), np.full(n, 0.01))],
                      rigid=[TiedType2([4], [[0, 1, 2, 3]], dsearch=1.)], loads=loads, T=0.01,
                      prescribed=[Prescribed(np.arange(4), (0, 1, 2, 3, 4, 5))])


def test_static_pull_lockstep():
    r"""Force and moment on a node tied to a clamped segment, compiled tie against torch.

    State, reactions and energies agree to 1e-12 (relative) over the whole run, the interface forces
    and impulses to 1e-11. The reaction moments are not zero."""
    st, sf, worst = _lockstep(_pull, 20)
    assert float(sf.rm[:4].abs().max()) > 0.
    _check_outputs(st, sf)


def _fuse_all(m):
    from crashproof.explicit.fused_contact import fuse_contacts
    from crashproof.explicit.fused_rigid import fuse_rigid
    from crashproof.explicit.fused_shell import fuse_model
    assert fuse_model(m, strict=True) == len(m.blocks)
    assert fuse_contacts(m) == len(m.contacts)
    assert fuse_rigid(m) == len(m.rigid)
    return m


def test_tied_impact_device_time_cpu():
    r"""Tied skin + compiled blocks + compiled TYPE25 in the device-time mode on the CPU"""
    mk = lambda: tied_model('type25')[0]
    mf = _fuse_all(mk())
    s = _solver(mf, device_time=True)
    assert s.device_time and s.device_time_support() == (True, '')
    del s
    st, sf, worst = _lockstep(mk, 300, rel=1e-9, fuse=_fuse_all, kw_f=dict(device_time=True), start_acc=100)
    imp = torch.as_tensor(tied_model('type25')[3])
    assert st.E['ALLIE'] > 0. and float(st.v[imp, 2].mean()) > -0.99 * 5000.   # the impact took place
    _check_outputs(st, sf, rel=1e-9)


def test_rupture_stays_in_torch():
    r"""A tie with ``rupture`` is not compiled: the reason is reported, and ``strict=True`` raises.

    The model does not support the device-time mode, and forcing the compiled class on the tie makes
    the solver raise ``NotImplementedError``."""
    m = _lap()
    m.rigid[0].rupture = TieRupture(fn_max=1.)
    rep = []
    assert ft.fuse_ties(m, report=rep) == 0 and type(m.rigid[0]) is TiedType2
    assert rep and 'rupture' in rep[0][2]
    assert 'rupture' in ft.why_not(m.rigid[0])
    with pytest.raises(NotImplementedError):
        ft.fuse_ties(m, strict=True)
    from crashproof.explicit.fused_shell import fuse_model
    assert fuse_model(m) == 1
    ok, why = CrashSolver(m).device_time_support()
    assert not ok and 'tied interface' in why and 'rupture' in why
    m.rigid[0].__class__ = ft.FusedTiedType2
    with pytest.raises(NotImplementedError):
        CrashSolver(m)


ABQ = """
*Node
1, 0., 0., 0.
2, 1., 0., 0.
3, 2., 0., 0.
4, 3., 0., 0.
5, 0., 1., 0.
6, 1., 1., 0.
7, 2., 1., 0.
8, 3., 1., 0.
11, 1.6, 0., 0.3
12, 2.6, 0., 0.3
13, 3.6, 0., 0.3
14, 1.6, 1., 0.3
15, 2.6, 1., 0.3
16, 3.6, 1., 0.3
*Element, type=S4R, elset=LO
1, 1, 2, 6, 5
2, 2, 3, 7, 6
3, 3, 4, 8, 7
*Element, type=S4R, elset=UP
4, 11, 12, 15, 14
5, 12, 13, 16, 15
*Nset, nset=LEFT
1, 5
*Nset, nset=UPN
11, 12, 13, 14, 15, 16
*Shell Section, elset=LO, material=STEEL
0.2, 5
*Shell Section, elset=UP, material=STEEL
0.2, 5
*Surface, name=SLO
LO, SPOS
*Surface, name=SUP
UP, SNEG
*Material, name=STEEL
*Density
7.85e-9,
*Elastic
210000., 0.3
*Tie, name=T1, position tolerance=0.5, no thickness
SUP, SLO
*Boundary
LEFT, ENCASTRE
*Initial Conditions, type=VELOCITY
UPN, 3, 2000.
UPN, 1, 500.
*Step, name=s, nlgeom=YES
*Dynamic, Explicit
, 2e-5
*End Step
"""


def test_abaqus_tie_lockstep(tmp_path):
    r"""The ``*TIE`` of an Abaqus deck, compiled tie against torch over at most 300 increments.

    State and energies agree to 1e-12 (relative), the interface forces and impulses to 1e-11."""
    from crashproof.explicit.from_abaqus import AbaqusWarning, model_from_abaqus
    p = os.path.join(str(tmp_path), 'tie.inp')
    with open(p, 'w') as f:
        f.write(ABQ.strip('\n') + '\n')

    def mk():
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', AbaqusWarning)
            return model_from_abaqus(p)
    m = mk()
    assert any(isinstance(r, TiedType2) for r in m.rigid)
    st, sf, worst = _lockstep(mk, 300, fuse=lambda m: (ft.fuse_ties(m, strict=True), m)[1])
    assert st.E['ALLIE'] > 0.
    _check_outputs(st, sf)


def test_radioss_type2_lockstep(tmp_path):
    r"""The ``/INTER/TYPE2`` of an OpenRadioss lap-joint deck, compiled tie against torch.

    State and energies agree to 1e-12 (relative) over at most 200 increments, the interface forces
    and impulses to 1e-11."""
    sys.path.insert(0, os.path.join(ROOT, 'verif', 'crash', 'connectors', 'tied'))
    otc = pytest.importorskip('or_tied_compare')
    from crashproof.explicit.from_radioss import model_from_radioss
    c = otc.build('lap')
    otc.write_deck(str(tmp_path), 'LAP', c)
    p = os.path.join(str(tmp_path), 'LAP_0000.rad')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        st, sf, worst = _lockstep(lambda: model_from_radioss(p), 200,
                                  fuse=lambda m: (ft.fuse_ties(m, strict=True), m)[1])
    _check_outputs(st, sf)


# ------------------------------------------------------------------------------------- CUDA
def _cuda_vs_cpu(mk, fuse, n, rel, **kw):
    from crashproof.explicit.determinism import set_deterministic
    set_deterministic(True)
    try:
        st = CrashSolver(mk())
        sf = CrashSolver(fuse(mk()), device='cuda', **kw)
        for _ in range(n):
            if st.t >= st.model.T * (1 - 1e-12):
                break
            st.step()
            sf.step()
        for name in STATE:
            _close(getattr(sf, name), getattr(st, name), rel, name)
        for q in ('ALLKE', 'ALLIE', 'ALLWK'):
            assert sf.E[q] == pytest.approx(st.E[q], rel=rel, abs=1e-30)
        _check_outputs(st, sf, rel=rel)
        return sf
    finally:
        set_deterministic(False)


@pytest.mark.skipif(not CUDA, reason='no CUDA')
@pytest.mark.parametrize('spotflag', [0, 4])
def test_lap_joint_cuda(spotflag):
    r"""Lap joint with the compiled tie on CUDA (reproducible sums) against the
    torch model on the CPU.

    State, energies and interface forces agree to 1e-11 (relative) after at most 300 increments."""
    _cuda_vs_cpu(lambda: _lap(spotflag), _fuse_tie, 300, 1e-11)


@pytest.mark.skipif(not CUDA, reason='no CUDA')
@pytest.mark.parametrize('graph', [False, True])
def test_tied_impact_cuda_device_time(graph):
    r"""Impact on a tied skin in the device-time mode on CUDA against the torch model on the CPU.

    State, energies and interface forces agree to 1e-9 (relative) after at most 300 increments, with
    and without a CUDA graph; with it, the graph is replayed."""
    sf = _cuda_vs_cpu(lambda: tied_model('type25')[0], _fuse_all, 300, 1e-9, device_time=True, cuda_graph=graph)
    assert sf.device_time
    if graph:
        assert sf._graph.replays > 0
