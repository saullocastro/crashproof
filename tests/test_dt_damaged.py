r"""Time step on the damaged moduli (``set_dt_damaged``), per-element time-step deletion
(``set_dt_delete(per_element=True)``) and the time-step options of the Shell3 and Shell4FI blocks.

* the stiffness ratio of the damaged time step equals the ratio of the largest membrane
  eigenvalues of the element (one-point strain operator, equal nodal masses) computed
  independently with numpy; an undamaged element keeps exactly its default time step;
* a squashed element whose plies have lost the in-plane stiffness across it (the state of the
  crushed composite tube: 0 ply failed in fibre compression, 90 ply with matrix compression
  damage) gets a larger time step and stays stable (no energy growth) over many increments,
  for Shell4, ShellQEPH, Shell4FI and Shell3; the compiled blocks equal the torch blocks;
* the PlyDamage single elements and the laminate of ``check_plydamage`` run through the full
  softening with the option, compiled equal to torch, energy balanced;
* per-element deletion thresholds, compiled equal to torch;
* defaults off; errors for blocks or materials the options do not cover.
"""
import math
import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'verif', 'crash', 'fused'))
sys.path.insert(0, os.path.join(ROOT, 'verif', 'crash', 'shell4'))

check_plydamage = pytest.importorskip('check_plydamage')
check_cases = pytest.importorskip('check_cases')
from crashproof.explicit import fused_shell  # noqa: E402
from crashproof.explicit.composite import LayeredSection, Ply, TsaiWuCompSh  # noqa: E402
from crashproof.explicit.model import CrashModel  # noqa: E402
from crashproof.explicit.ply_damage import SV, HashinCriterion, PlyDamage  # noqa: E402
from crashproof.explicit.shell3 import Shell3  # noqa: E402
from crashproof.explicit.shell4 import Shell4, ShellQEPH, set_dt_damaged, set_dt_delete  # noqa: E402
from crashproof.explicit.shell4fi import Shell4FI  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402

TOL = 1e-12
#: ply of the composite tube (mm, ms, g, MPa)
PLY = dict(E1=120000., E2=8000., nu12=0.3, G12=4500., rho=1.55e-3, G13=4500., G23=3000.)


def ply_material():
    cr = HashinCriterion(2000., 1200., 50., 200., 80.)
    return PlyDamage(PLY['E1'], PLY['E2'], PLY['nu12'], PLY['G12'], PLY['rho'], cr, (80., 60., 0.5, 1.5),
                     G13=PLY['G13'], G23=PLY['G23'])


def _quad(L=1., W=0.05, skew=0.):
    X = np.array([[0., 0., 0.], [W, 0., 0.], [W + skew, L, 0.], [skew, L, 0.]])
    return X, np.array([[0, 1, 2, 3]])


def _model(cls, angles=(0., 90.), fused=False, L=1., W=0.05, skew=0., v0=0., seed=0, tri=False, squeeze=0.):
    r"""One element of the [angles] laminate (0.25 mm plies; the 0 axis along x)"""
    mat = ply_material()
    sec = LayeredSection([Ply(0.25, a, mat) for a in angles])
    X, conn = _quad(L, W, skew)
    if tri:
        conn = np.array([[0, 1, 2], [0, 2, 3]])
    kw = dict(N=sec.N)
    if cls is Shell4 and fused:
        cls = fused_shell.FusedShell4
    elif cls is ShellQEPH and fused:
        cls = fused_shell.FusedShellQEPH
    blk = cls(conn, 0.25 * len(angles), sec, **kw)
    nn = len(X)
    V = None
    if v0:
        rng = np.random.default_rng(seed)
        V = v0 * rng.standard_normal((nn, 3))
        V -= V.mean(0)
    W0 = None if not v0 else 0.2 * v0 * np.random.default_rng(seed + 1).standard_normal((nn, 3))
    if squeeze:                                            # the width closes at 2 squeeze
        V = np.zeros((nn, 3)) if V is None else V
        V[:, 0] += squeeze * np.array([1., -1., -1., 1.])
    m = CrashModel(X0=X, rot=np.ones(nn, bool), blocks=[blk], v0=V, w0=W0, T=1.)
    return m, blk


def _inject(blk, dv, failed=None, eps=None):
    r"""Damage ``dv`` (per ply: 4 values), failed flags and strain ``eps`` (ply axes) at the points"""
    for k in range(blk.N):
        x = blk.sv[..., k, :]
        x[..., SV['dv']] = torch.as_tensor(dv[k], dtype=x.dtype)
        x[..., SV['d']] = torch.as_tensor(dv[k], dtype=x.dtype)
        x[..., SV['f']] = (torch.as_tensor(dv[k]) > 0).to(x.dtype)     # initiated where damaged
        if failed is not None:
            x[..., SV['failed']] = float(failed[k])
        if eps is not None:
            x[..., SV['eps']] = torch.as_tensor(eps[k], dtype=x.dtype)


#: the crushed state across x: 0 ply failed in fibre compression, 90 ply matrix compression;
#: both shear-damaged (ds = 1); compressive strain along x
CRUSHED = dict(dv=[(0., 1., 0., 1.), (0., 0., 0., 1.)], failed=[1., 0.],
               eps=[(-0.5, 0., 0.), (0., -0.5, 0.)])


# ---------------------------------------------------------------------------------------------
def test_defaults_and_errors():
    r"""The time-step options are off by default, and unsupported blocks, plies
    or values are refused.

    A ``floor`` outside (0, 1], a block without layers named explicitly, and a layered section with
    ``TsaiWuCompSh`` plies raise ``ValueError``. Shell3 gets no current time step without the
    options."""
    m, blk = _model(Shell4)
    assert blk.dt_damaged is False and blk.dt_delete_per_element is False
    with pytest.raises(ValueError):
        set_dt_damaged(m, floor=0.)
    with pytest.raises(ValueError):
        set_dt_damaged(m, floor=1.5)
    # a non-layered block named explicitly
    mc, bc = check_cases.build(check_cases.CASES['qal_plate_impulse'], False)
    assert set_dt_damaged(mc) == []
    with pytest.raises(ValueError):
        set_dt_damaged(mc, blocks=[0])
    # a layered section with a ply the option does not cover
    tw = TsaiWuCompSh(120000., 8000., 0.3, 4500., 1.55e-3, 4500., 3000., 1800., 60., 1200., 200., 80., 80.)
    sec = LayeredSection([Ply(0.25, 0., tw), Ply(0.25, 90., tw)])
    X, conn = _quad()
    m2 = CrashModel(X0=X, rot=np.ones(4, bool), blocks=[Shell4(conn, 0.5, sec, N=2)], T=1.)
    with pytest.raises(ValueError):
        set_dt_damaged(m2, blocks=[0])
    # Shell3 has its time step of the initial geometry without options (less only when an element is crushed: test_shell3.py)
    m3, b3 = _model(Shell3, tri=True)
    s3 = CrashSolver(m3)
    assert 'stable_dt_current' not in b3.__dict__ and torch.equal(b3.stable_dt_current(s3), b3.stable_dt())


def _ratio_numpy(blk, xe):
    r"""Largest membrane eigenvalue of the one-point element (B^T C B, equal masses) with the
    damaged and undamaged section stiffness, from numpy"""
    R, bx, by, xl, yl, zl, A = Shell4.geometry(blk, xe)
    bx, by = bx[0].numpy(), by[0].numpy()
    B = np.zeros((3, 8))
    B[0, 0::2], B[1, 1::2], B[2, 0::2], B[2, 1::2] = bx, by, by, bx
    sec = blk.material
    C, C0 = np.zeros((3, 3)), np.zeros((3, 3))
    for k in range(blk.N):
        m = sec.plies[sec.ply_of_point[k]].material
        th = math.radians(sec.plies[sec.ply_of_point[k]].angle) + float(sec.psi[0])
        c, s = math.cos(th), math.sin(th)
        T = np.array([[c * c, s * s, c * s], [s * s, c * c, -c * s], [-2 * c * s, 2 * c * s, c * c - s * s]])
        sv = blk.sv[0, k][None]
        t1, t2, _ = m.signs(sv[:, SV['eps']], sv[:, SV['dv']])
        df, dm, ds = [float(x) for x in m._select(sv[:, SV['dv']], t1, t2)]
        for (a, b, h), CC in (((df, dm, ds), C), ((0., 0., 0.), C0)):
            D = 1. - (1. - a) * (1. - b) * m.nu12 * m.nu21
            Q = np.array([[(1 - a) * m.E1 / D, (1 - a) * (1 - b) * m.nu21 * m.E1 / D, 0.],
                          [(1 - a) * (1 - b) * m.nu21 * m.E1 / D, (1 - b) * m.E2 / D, 0.], [0., 0., (1 - h) * m.G12]])
            CC += float(blk.wN[k]) * T.T @ Q @ T
    lam = np.linalg.eigvalsh(B.T @ C @ B)[-1]
    lam0 = np.linalg.eigvalsh(B.T @ C0 @ B)[-1]
    return lam / lam0


@pytest.mark.parametrize('cls', [Shell4, ShellQEPH])
def test_ratio_against_numpy(cls):
    r"""Time step of a damaged element against the membrane eigenvalues computed with numpy.

    The step grows by `1 / sqrt(r)`, `r` the ratio of the largest eigenvalues of `B^T C B` with the
    damaged and undamaged section stiffness, to `1e-10 / r`. An undamaged element keeps exactly its
    default step."""
    # moderate damage: the membrane ratio is above the transverse-shear bound and the floor
    m, blk = _model(cls, angles=(30., -60.), W=0.4, skew=0.2)
    s = CrashSolver(m)
    xe = (s.X0 + s.u)[blk.c]
    d0 = float(blk.stable_dt_current(s)[0])
    blk.dt_damaged = True
    assert float(blk.stable_dt_current(s)[0]) == d0        # undamaged: exactly the default
    _inject(blk, dv=[(0.3, 0.2, 0.6, 0.5), (0.1, 0.4, 0.7, 0.2)], eps=[(0.001, -0.002, 0.003), (-0.001, 0.001, 0.)])
    r = _ratio_numpy(blk, xe)
    d1 = float(blk.stable_dt_current(s)[0])
    assert 0.01 < r < 0.9
    assert abs(d1 / d0 - 1. / math.sqrt(r)) < 1e-10 / r


def _no_growth(e, frac=0.01):
    r"""No secular growth of the energy error: the leapfrog energy measure oscillates by a few
    per cent of its level, an unstable mode grows exponentially over the 3,000 increments"""
    n = len(e) // 3
    return e[-n:].max() <= (1. + frac) * e[:n].max() and e.min() >= 0.5 * e[0]


def _energy_run(cls, fused=False, n=3000, floor=0.01, tri=False):
    m, blk = _model(cls, v0=0.05, tri=tri, fused=fused)
    set_dt_damaged(m, floor=floor)
    s = CrashSolver(m)
    _inject(blk, **CRUSHED)
    if fused:              # the compiled block keeps the time steps of its last forces call
        blk._u_ref = None
    dt0 = float(blk.stable_dt_of((s.X0 + s.u)[blk.c]).min())
    ke0 = None
    H = dict(u=[], dt=[], ke=[])
    for _ in range(n):
        s.step()
        ke0 = float(s.E['ALLKE']) if ke0 is None else ke0
        H['u'].append(s.u.clone())
        H['dt'].append(float(s.dt))
        H['ke'].append(float(s.E['ALLKE']) + float(s.E['ALLIE']) - float(s.E['ALLWK']))
    return m, blk, s, H, dt0


@pytest.mark.parametrize('cls', [Shell4, ShellQEPH, Shell4FI])
def test_crushed_element_stable(cls):
    r"""A crushed quadrilateral laminate runs 3000 increments on the larger time
    step without energy growth.

    The step stays above 2 times the default (1.3 for QEPH, whose ratio is at most `1 / sqrt(0.5)`).
    The largest energy of the last third of the run is at most 1 % above that of the first third:
    the leapfrog energy oscillates by a few per cent, an unstable mode would grow exponentially."""
    m, blk, s, H, dt0 = _energy_run(cls)
    assert bool(blk.active.all())
    grow = 1.3 if cls is ShellQEPH else 2.                  # QEPH: at most 1/sqrt(0.5)
    assert min(H['dt']) > grow * 0.9 * dt0                  # the option enlarged the time step
    e = np.array(H['ke'])
    assert _no_growth(e), (e[:len(e) // 3].max(), e[-len(e) // 3:].max(), e[0])


def test_crushed_triangles_stable():
    r"""As ``test_crushed_element_stable`` for two Shell3 triangles.

    The time step stays above 1.5 times the default, and the energy of the last third of the 3000
    increments is at most 1 % above that of the first third."""
    m, blk, s, H, dt0 = _energy_run(Shell3, tri=True)
    assert min(H['dt']) > 1.5 * 0.9 * dt0
    e = np.array(H['ke'])
    assert _no_growth(e), (e[:len(e) // 3].max(), e[-len(e) // 3:].max(), e[0])


@pytest.mark.parametrize('cls', [Shell4, ShellQEPH])
def test_crushed_element_compiled(cls):
    r"""Compiled Shell4 and QEPH against torch on the crushed element with the damaged time step.

    Displacements, time steps, stresses and state variables agree to 1e-12 (relative) over 500
    increments."""
    _, b0, _, H0, _ = _energy_run(cls, n=500)
    _, b1, _, H1, _ = _energy_run(cls, fused=True, n=500)
    assert type(b1).__name__.startswith('Fused')
    assert check_cases.rel(torch.stack(H1['u']), torch.stack(H0['u'])) < TOL
    assert check_cases.rel(torch.tensor(H1['dt']), torch.tensor(H0['dt'])) < TOL
    for k in ('sig', 'sv'):
        assert check_cases.rel(getattr(b1, k), getattr(b0, k), 1e-6 * PLY['E1'] if k == 'sig' else 0.) < TOL


@pytest.mark.parametrize('name', ['mt/hashin', 'mc/hashin', 'sh/puck', 'fc/hashin', 'mc/puck_qeph', 'lam/hashin',
                                  'lam/hashin_mixed_visc'])
def test_plydamage_cases_compiled(name):
    r"""Compiled against torch through the softening of PlyDamage with the damaged time step.

    Single elements agree to 1e-12 in all quantities. The laminates agree to 1e-5, because round-off
    grows through the damage thresholds (up to 2.4e-7 measured), and their discrete flags are not
    compared. The number of deleted elements is the same."""
    case, kw = check_plydamage.CASES[name]
    d, k, _, sm = check_plydamage.run_pair(case, None, 'cpu', hook=set_dt_damaged, **kw)
    # laminate: torch and compiled first part at the damage onset (increment ~7560 of 20,500,
    # 1e-12, with and without the option) and the round-off grows through the damage
    # thresholds (u: 1.8e-11 without, 8e-10 with the option; energies with ALLDMD 6e-8 and
    # 8e-8, without the option ~1e-8; dt 0 to 9e-11, damage df up to 2.4e-7, varying from run
    # to run with the thread order); the kernel itself is checked to TOL on the single elements
    # one failure flag of the mixed-viscosity laminate flips an increment apart (a damage
    # variable at its threshold): the discrete flags of the laminate are checked through the
    # deleted elements at the end
    lam = name.startswith('lam')
    tol = 1e-5 if lam else TOL
    for key in check_plydamage.KEYS:
        if lam and key in ('f', 'fail', 'off', 'act'):
            continue
        assert d.get(key, 0.) < tol, (name, key, d.get(key))
    n0, n1 = sm['deleted'].split('/')
    assert n0 == n1


@pytest.mark.parametrize('name', ['mc/hashin', 'sh/hashin', 'lam/hashin'])
def test_plydamage_cases_energy(name):
    r"""Through the full softening: the energy balance with the option is as good as without"""
    case, kw = check_plydamage.CASES[name]
    err = []
    for opt in (False, True):
        m, B = check_plydamage.build(case, False, **kw)
        if opt:
            set_dt_damaged(m)
        s = CrashSolver(m)
        e, w = 0., 1e-30
        while s.t < m.T * (1 - 1e-12):
            s.step()
            e = max(e, abs(float(s.E['ALLIE']) + float(s.E['ALLKE']) - float(s.E['ALLWK'])))
            w = max(w, abs(float(s.E['ALLWK'])))
        err.append(e / w)
    assert err[1] < max(2. * err[0], 1e-3), err


# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize('name', ['qal_plate_impulse', 'al_plate_impulse'])
def test_per_element_threshold(name):
    r"""Per-element deletion threshold equals `max(ratio * dt_e, dt)`, `dt_e`
    the initial element step.

    The tolerance is 1e-15 (relative); the absolute limit ``dt`` is stored unchanged."""
    m, blk = check_cases.build(check_cases.CASES[name], False)
    set_dt_delete(m, dt=1e-12, ratio=0.5, per_element=True)
    CrashSolver(m)
    thr = blk._dt_threshold()
    assert torch.is_tensor(thr) and blk._dt_del == 1e-12
    assert check_cases.rel(thr, torch.clamp(0.5 * blk.stable_dt(), min=1e-12)) < 1e-15


def _run_del(name, fused, **kw):
    m, blk = check_cases.build(check_cases.CASES[name], fused)
    set_dt_delete(m, **kw)
    s = CrashSolver(m)
    H = dict(u=[], dt=[], dte=[])
    for _ in range(150):
        s.step()
        H['u'].append(s.u.clone())
        H['dt'].append(float(s.dt))
        H['dte'].append(blk.stable_dt_current(s).clone())
    return blk, H


@pytest.mark.parametrize('name', ['qal_plate_impulse', 'al_plate_impulse'])
def test_per_element_deletion_compiled(name):
    r"""Per-element time-step deletion, compiled against torch: the same elements are deleted.

    The ratio is chosen from a run without deletion, so that some elements fall below it.
    Displacements and time steps agree to 1e-12 (relative) over 150 increments."""
    b, H = _run_del(name, False)
    m, blk = check_cases.build(check_cases.CASES[name], False)
    CrashSolver(m)
    dte0 = blk.stable_dt()
    rmin = float((torch.stack(H['dte']).min(0).values / dte0).min())
    ratio = rmin + 0.2 * (1. - rmin)                       # some elements fall below it
    res = []
    for fused in (False, True):
        b, H = _run_del(name, fused, ratio=ratio, per_element=True)
        nd = int((~b.active).sum())
        assert nd > 0
        res.append((b, H, nd))
    (b0, H0, n0), (b1, H1, n1) = res
    assert n0 == n1 and bool((b0.active == b1.active).all())
    assert check_cases.rel(torch.stack(H1['u']), torch.stack(H0['u'])) < TOL
    assert check_cases.rel(torch.tensor(H1['dt']), torch.tensor(H0['dt'])) < TOL


# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize('cls', [Shell3, Shell4FI])
def test_dt_delete_shell3_shell4fi(cls):
    r"""Time-step deletion of Shell3 and Shell4FI: elements below the threshold are deleted"""
    def run(**kw):
        m, blk = _model(cls, W=0.3, tri=cls is Shell3, squeeze=3.)
        if kw:
            set_dt_delete(m, **kw)
        s = CrashSolver(m)
        _inject(blk, **CRUSHED)                             # no stiffness across: the width closes
        dte = []
        for _ in range(400):
            s.step()
            dte.append(blk._dt_now((s.X0 + s.u)[blk.c]).min())
            if not bool(blk.active.any()):
                break
        return blk, s, dte
    b, s, dte = run()
    lo, hi = float(min(dte)), float(dte[0])
    assert lo < 0.95 * hi
    b, s, dte = run(dt=lo + 0.5 * (hi - lo))
    assert int((~b.active).sum()) > 0
