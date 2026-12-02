r"""Tests of :mod:`fextorch.explicit.from_radioss` (model from an OpenRadioss deck) and of the
time-history runner ``verif/crash/run_rad.py``

- a deck written here with most supported keywords: the objects built (blocks, BCs with a skew,
  imposed motions and loads with their functions and scale factors, initial velocities, rigid
  body with its slave BC dropped, added mass, rigid wall, interfaces, engine options) and the
  column layout of the time history;
- the clamped-plate deck of ``verif/crash/shell4/runs/plate`` run through the builder and the
  runner against its OpenRadioss time history (latest-20260615): energies and displacement of
  the centre to 2e-5;
- unsupported keywords raise (or warn with ``strict=False``); ``/AMS`` raises;
- ``Idel``: contact switched off for the segments and nodes of eroded elements.
"""
import os
import sys
import warnings

import numpy as np
import pytest
import torch

from fextorch.explicit.from_radioss import function_amplitude, model_from_radioss
from fextorch.explicit.model import CrashModel
from fextorch.explicit.solver import CrashSolver
from fextorch.radioss import RadiossWarning

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'verif', 'crash'))
import run_rad  # noqa: E402

PLATE = os.path.join(ROOT, 'verif', 'crash', 'shell4', 'runs', 'plate')


def f20(x):
    return '%20s' % ('%.10g' % x)


def i10(i):
    return '%10d' % i


def write_deck(path, name='FEAT', extra_starter=(), extra_engine=(), shells=True):
    r"""A deck with 2 x 1 shells (part 1), a free node as rigid-body master, a TYPE7 and a
    TYPE25, a rigid wall, loads, functions, a skew, added mass and time histories"""
    X = {1: (0, 0, 0), 2: (10, 0, 0), 3: (20, 0, 0), 4: (0, 10, 0), 5: (10, 10, 0),
         6: (20, 10, 0), 7: (5, 5, 1.0), 8: (15, 5, 1.0), 9: (30, 5, 0), 10: (10, 8, 1.0)}
    L = ['#RADIOSS STARTER', '/BEGIN', name, '      2026         0',
         '                  kg                  mm                  ms',
         '                  kg                  mm                  ms', '/TITLE', name, '/NODE']
    L += [i10(k) + ''.join(f20(c) for c in v) for k, v in X.items()]
    L += ['/MAT/PLAS_JOHNS/1', 'steel', f20(7.85e-6),
          f20(210.) + f20(0.3) + i10(0) + i10(0) + f20(0.),
          f20(0.3) + f20(0.5) + f20(0.3) + f20(0.4) + f20(0.),
          f20(0.01) + f20(1e-3) + i10(0) + i10(0) + f20(0.) + f20(0.), f20(0.) * 4,
          '/MAT/LAW1/2', 'elastic', f20(7.85e-6), f20(210.) + f20(0.3)]
    L += ['/PROP/SHELL/1', 'shell', i10(4) + i10(0) * 4 + ' ' * 10 + f20(0.),
          f20(0.) * 5, i10(3) + ' ' * 10 + f20(1.5) + f20(0.) + ' ' * 10 + i10(1) + i10(1) + i10(0),
          '/PROP/SHELL/2', 'shell N0', i10(0) * 5 + ' ' * 10 + f20(0.),
          f20(0.02) + f20(0.) * 4, i10(0) + ' ' * 10 + f20(1.0) + f20(0.) + ' ' * 10 + i10(0) * 3]
    if shells:
        L += ['/PART/1', 'plate', i10(1) + i10(1) + i10(0),
              '/SHELL/1', i10(1) + i10(1) + i10(2) + i10(5) + i10(4),
              i10(2) + i10(2) + i10(3) + i10(6) + i10(5),
              '/PART/2', 'pads', i10(2) + i10(2) + i10(0),
              '/SHELL/2', i10(3) + i10(7) + i10(8) + i10(10) + i10(10)]
    L += ['/GRNOD/NODE/1', 'clamped', i10(1) + i10(4),
          '/SKEW/FIX/5', 'swap x y', f20(0.) * 3, f20(1.) + f20(0.) + f20(0.),
          f20(0.) + f20(0.) + f20(1.),
          '/BCS/1', 'clamp', '   111 111' + i10(0) + i10(1),
          '/GRNOD/NODE/2', 'in skew', i10(3),
          '/BCS/2', 'skew y', '   010 000' + i10(5) + i10(2),
          '/FUNCT/1', 'ramp', f20(0.) + f20(0.), f20(1.) + f20(1.),
          '/GRNOD/NODE/3', 'pulled', i10(6),
          '/IMPVEL/1', 'pull', i10(1) + '%10s' % 'X' + i10(0) * 2 + i10(3) + i10(0) * 2,
          f20(2.) + f20(0.5) + f20(0.) + f20(0.),
          '/CLOAD/1', 'push', i10(1) + '%10s' % 'Z' + i10(0) * 2 + i10(2) + i10(0)
          + f20(0.) + f20(-3.),
          '/GRNOD/NODE/4', 'moving', i10(2) + i10(5),
          '/INIVEL/TRA/1', 'v0', f20(1.) + f20(0.) + f20(-2.) + i10(4) + i10(0), f20(0.) + i10(0),
          '/GRNOD/NODE/5', 'body', i10(3) + i10(6),
          '/RBODY/1', 'body', i10(9) + i10(0) * 3 + f20(2.) + i10(5) + i10(0) * 3,
          f20(0.) * 3, f20(0.) * 3, i10(0) * 2,
          '/ADMAS/0/1', 'add', f20(0.5) + i10(2),
          '/GRNOD/NODE/6', 'wall nodes', i10(2) + i10(5),
          '/RWALL/PLANE/1', 'floor', ' ' * 10 + i10(0) + i10(6) + i10(0),
          f20(0.) * 4 + i10(0), f20(0.) + f20(0.) + f20(-5.), f20(0.) + f20(0.) + f20(1.),
          '/GRNOD/NODE/7', 'pad nodes', i10(7) + i10(8) + i10(10),
          '/SURF/PART/8', 'plate', i10(1),
          '/SURF/PART/9', 'pads', i10(2),
          '/INTER/TYPE7/1', 'pads on plate', i10(7) + i10(8) + i10(0) * 3 + ' ' * 10 + i10(0) * 4,
          f20(0.) * 3 + ' ' * 20 + i10(0) * 2, f20(0.) * 4 + i10(0) * 2,
          f20(0.) + f20(0.1) + f20(0.) * 3, ' ' * 7 + '000' + ' ' * 20 + i10(0) + f20(0.) * 3,
          i10(0) * 2 + f20(0.) + i10(0) * 3 + f20(0.) + i10(0),
          '/INTER/TYPE25/2', 'self', i10(8) + i10(9) + i10(0) * 4 + ' ' * 10 + i10(1) + i10(1)
          + i10(0), i10(0) + ' ' * 10 + f20(0.) * 4, f20(0.) * 2 + i10(0) * 2 + f20(0.) * 2,
          f20(0.) + f20(0.2) + f20(0.) * 3,
          ' ' * 7 + '000' + ' ' * 10 + i10(0) * 2 + f20(0.) + i10(0) + ' ' * 10 + f20(0.),
          i10(0) * 2 + f20(0.) + ' ' * 10 + i10(0) + f20(0.) + ' ' * 10 + i10(0),
          '/TH/PART/1', 'parts', 'DEF       ', i10(1) + i10(2),
          '/TH/NODE/2', 'nodes', 'DEF       ', i10(2) + i10(0), i10(9) + i10(0),
          '/TH/RBODY/3', 'bodies', 'DEF       ', i10(1),
          '/TH/RWALL/4', 'walls', 'DEF       ', i10(1),
          '/TH/INTER/5', 'inters', 'DEF       ', i10(1) + i10(2),
          '/TH/SHEL/6', 'shells', 'DEF       ', i10(1) + i10(0)]
    L += list(extra_starter) + ['/END']
    st = os.path.join(path, name + '_0000.rad')
    with open(st, 'w') as f:
        f.write('\n'.join(L) + '\n')
    E = ['/RUN/%s/1' % name, f20(0.05), '/TFILE/4', f20(0.01), '/DT/NODA/CST', f20(0.8) + f20(5e-3),
         '/ANIM/DT', f20(0.) + f20(1.), '/PRINT/-100'] + list(extra_engine)
    with open(os.path.join(path, name + '_0001.rad'), 'w') as f:
        f.write('\n'.join(E) + '\n')
    return st


def build(path, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RadiossWarning)
        return model_from_radioss(path, **kw)


def test_deck_objects(tmp_path):
    from fextorch.explicit.shell4 import Shell4
    from fextorch.explicit.contact import Type7, Type25
    st = write_deck(str(tmp_path))
    m = build(st)
    info = m.radioss
    # parts and blocks
    assert set(info.parts) == {1, 2}
    b1, b2 = info.parts[1], info.parts[2]
    assert isinstance(b1, Shell4) and b1.ishell == 4 and b1.N == 3 and b1.ithick
    assert b1.material.iplas == 1 and b1.material.h.c == 0.01
    assert np.allclose(b1.t0, 1.5) and b1.hm == 0.01 and b1.hg_energy == 'radioss'
    # N = 0 with an elastic material: 5 points; Ishell 0: 1; Ithick 0: constant; hm given
    assert b2.N == 5 and b2.ishell == 1 and not b2.ithick and b2.hm == 0.02
    assert any('N = 0' in n for n in info.notes)
    assert m.rot[[0, 1, 2, 3, 4, 5, 6, 7, 9]].all() and not m.rot[8]
    # boundary conditions: clamp, skew (local y = global x), slave BC dropped (node 3 is a slave)
    pres = {(tuple(p.nodes), p.dofs, p.kind) for p in m.prescribed}
    assert ((0, 3), (0, 1, 2, 3, 4, 5), 'fixed') in pres
    assert not any(2 in p.nodes and p.kind == 'fixed' for p in m.prescribed)
    assert any('slave' in n for n in info.notes)
    # /IMPVEL on node 6 (a slave) is dropped too; check the function scaling on a copy instead
    amp, fs = function_amplitude(info.deck, 1, 2., 0.5)
    assert fs == 0.5 and np.isclose(amp(1.0), 0.5) and np.isclose(amp(4.0), 2.0)   # extrapolated
    # load: Fscale -3 on node 2 along z, Ascale 0 -> 1
    ld = m.loads[0]
    assert ld.dof == 2 and ld.value == -3. and list(ld.nodes) == [2] and np.isclose(ld.amplitude(0.5), 0.5)
    # initial velocities, added mass
    assert np.allclose(m.v0[[1, 4]], [1., 0., -2.]) and np.allclose(m.v0[0], 0.)
    assert np.isclose(m.added_mass[2], 0.5) and np.isclose(m.added_mass.sum(), 0.5)
    # rigid body
    rb = info.rbodies[1]
    assert rb.master == 8 and list(rb.slaves) == [2, 5] and rb.mass_card == 2.
    # wall, interfaces
    assert len(m.walls) == 1 and m.walls[0] is info.walls[1]
    assert isinstance(info.interfaces[1], Type7) and isinstance(info.interfaces[2], Type25)
    ct7 = info.interfaces[1]
    assert ct7.fric == 0.1 and list(ct7.secondary_np) == [6, 7, 9] and ct7.sec_surf is not None
    ct25 = info.interfaces[2]
    assert ct25.idel == 1 and ct25.iedge == 1 and ct25.fric == 0.2
    assert ct25.surf1.ns == 2 and ct25.surf2.ns == 1 and np.allclose(ct25.surf1.thick_np, 1.5)
    assert np.allclose(ct25.surf1.kseg_np, 210. * 1.5)
    # engine: end time, /TFILE, /DT/NODA/CST as mass scaling
    assert m.T == 0.05 and info.tfile == 0.01
    assert m.dt_factor == 0.8 and m.dt_min_target == 5e-3


def test_skew_bc(tmp_path):
    st = write_deck(str(tmp_path))
    m = build(st)
    # /BCS/2 fixes the local y of skew 5 at node 3; but node 3 is a rigid-body slave: dropped.
    # Rebuild without the rigid body to see the skew mapping (local y = global x).
    txt = open(st).read()
    i = txt.index('/RBODY/1')
    j = txt.index('/ADMAS/0/1')
    open(st, 'w').write(txt[:i] + txt[j:])
    m = build(st)
    p = [p for p in m.prescribed if list(p.nodes) == [2] and p.kind == 'fixed']
    assert len(p) == 1 and p[0].dofs == (0,)
    q = [p for p in m.prescribed if list(p.nodes) == [5] and p.kind == 'velocity']
    assert len(q) == 1 and q[0].dofs == (0,) and q[0].value == 0.5


def test_th_layout_and_run(tmp_path):
    st = write_deck(str(tmp_path))
    m = build(st)
    s = CrashSolver(m)
    w = run_rad.THWriter(m, s)
    h = w.header
    # 1 + 22 globals, 2 parts x 9, interfaces 2 x 6, wall 6, nodes 2 x 6, shell 11, rbody 9
    assert len(h) == 23 + 18 + 12 + 6 + 12 + 11 + 9
    assert h[23].startswith('plate') and h[23].endswith(' IE ')
    assert h[41].startswith('inters') and ' var 41' in h[41]
    assert h[53].startswith('walls') and h[59].startswith('nodes')
    assert h[-1].startswith('bodies') and h[-1].endswith('var %d' % (len(h) - 1))
    assert h[53] == '%-40s %s %-40s var %d' % ('walls', 1, 'floor', 53)
    hdr, rows, s = run_rad.run(st, out=str(tmp_path / 'out.csv'), verbose=False, model=m)
    rows = np.array(rows)
    assert rows.shape[1] == len(hdr) and rows.shape[0] >= 5     # t = 0, 0.01, ..., 0.05
    assert np.all(np.isnan(rows[:, 71:82]))                      # shells: not written
    assert np.isfinite(rows[:, :23]).all()
    # mass and added mass of the mass scaling
    assert rows[0, 17] > 0 and np.isclose(rows[0, 18], 100 * rows[0, 17] / float(s.mass.sum()))
    head, data = run_rad.read_csv(str(tmp_path / 'out.csv'))
    assert head == [x.strip() for x in hdr] and np.allclose(np.nan_to_num(data), np.nan_to_num(rows))


@pytest.mark.skipif(not os.path.exists(os.path.join(PLATE, 'PLATET01.csv')),
                    reason='OpenRadioss time history of the plate not available')
def test_plate_against_openradioss():
    st = os.path.join(PLATE, 'PLATE_0000.rad')
    hdr, rows, s = run_rad.run(st, verbose=False)
    ho, do = run_rad.read_csv(os.path.join(PLATE, 'PLATET01.csv'))
    res = {j: d for j, _, d, _ in run_rad.compare((ho, do), (hdr, np.array(rows)), quiet=True)}
    # internal, kinetic, rotation and hourglass energies, external work, centre displacement z
    for j in (1, 2, 8, 9, 12, 25):
        assert res[j] < 2e-5, (j, res[j])


def test_unsupported(tmp_path):
    st = write_deck(str(tmp_path), extra_starter=['/SPRING/3', i10(1) + i10(1) + i10(2)])
    with pytest.raises(NotImplementedError, match='/SPRING'):
        build(st)
    m = build(st, strict=False)
    assert any('/SPRING' in u for u in m.radioss.unsupported)
    st = write_deck(str(tmp_path), name='AMS', extra_starter=['/AMS', i10(0)])
    with pytest.raises(NotImplementedError, match='AMS'):
        build(st)
    st = write_deck(str(tmp_path), name='DTAMS', extra_engine=['/DT/AMS', f20(0.67) + f20(1e-3)])
    with pytest.raises(NotImplementedError, match='AMS'):
        build(st)


class _Stub:
    r"""Pseudo-block: nodal masses, a fixed time step, an ``active`` mask, no forces"""

    def __init__(self, m, ne):
        self.m, self.ne = np.asarray(m, float), ne

    def setup(self, s):
        self.eint = torch.zeros(1, dtype=s.dtype)
        self.active = torch.ones(self.ne, dtype=torch.bool)

    def masses(self, scale):
        m = torch.as_tensor(self.m)
        return m, torch.zeros_like(m)

    def stable_dt(self):
        return torch.full((1,), 1e-3, dtype=torch.float64)

    def forces(self, s, dt):
        pass


@pytest.mark.parametrize('idel', [0, 1])
def test_idel(idel):
    from fextorch.explicit.contact import Surface, Type25
    # plate A (2 segments, nodes 0-5) and a pad B (1 segment, nodes 6-9) moving onto segment 0
    X = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [0, 1, 0], [1, 1, 0], [2, 1, 0],
                  [0.2, 0.2, 0.012], [0.8, 0.2, 0.012], [0.8, 0.8, 0.012], [0.2, 0.8, 0.012]], float)
    blk = _Stub(np.full(10, 1e-3), 3)
    A = Surface([[0, 1, 4, 3], [1, 2, 5, 4]], thick=0.01, kseg=1e3,
                elements=[(blk, np.array([0, 1]), np.array([0, 1]))])
    B = Surface([[6, 7, 8, 9]], thick=0.01, kseg=1e3, elements=[(blk, np.array([2]), np.array([0]))])
    ct = Type25(A, B, idel=idel, vis_s=0.)
    v0 = np.zeros((10, 3))
    v0[6:, 2] = -5.                   # the pad hits segment 0 in the first increment
    model = CrashModel(X0=X, blocks=[blk], contacts=[ct], v0=v0, T=1.)
    s = CrashSolver(model)
    s.step()
    f0 = float(s.fcont.abs().sum())
    assert f0 > 0
    blk.active[0] = False             # the element under the pad is eroded
    s.step()
    f1 = float(s.fcont.abs().sum())
    if idel:
        # segment 0 is gone and the pad is not over segment 1: no contact remains
        assert f1 == 0.
    else:
        assert f1 > 0.5 * f0
    blk.active[2] = False             # the pad is eroded too
    s.step()
    assert (float(s.fcont.abs().sum()) == 0.) == bool(idel)
