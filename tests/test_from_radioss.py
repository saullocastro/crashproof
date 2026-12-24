r"""Tests of :mod:`crashproof.explicit.from_radioss` (model from an OpenRadioss deck) and of the
time-history runner ``verif/crash/run_rad.py``

- a deck written here with most supported keywords: the objects built (blocks, BCs with a skew,
  imposed motions and loads with their functions and scale factors, initial velocities, rigid
  body with its slave BC dropped, added mass, rigid wall, interfaces, engine options) and the
  column layout of the time history; its run stays bounded and closes the energy balance;
- the clamped-plate deck of ``verif/crash/shell4/runs/plate`` run through the builder and the
  runner against its OpenRadioss time history (latest-20260615): energies and displacement of
  the centre to 2e-5;
- unsupported keywords and degenerate 4-node shells raise (or warn with ``strict=False``)
  (``/AMS``: tests/test_ams.py);
- ``Idel``: contact switched off for the segments and nodes of eroded elements.
"""
import os
import sys
import warnings

import numpy as np
import pytest
import torch

from crashproof.explicit.from_radioss import function_amplitude, model_from_radioss, solver_from_radioss
from crashproof.explicit.model import CrashModel
from crashproof.explicit.solver import CrashSolver
from crashproof.radioss import RadiossWarning

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'verif', 'crash'))
import run_rad  # noqa: E402

PLATE = os.path.join(ROOT, 'verif', 'crash', 'shell4', 'runs', 'plate')


def f20(x):
    return '%20s' % ('%.10g' % x)


def i10(i):
    return '%10d' % i


def write_deck(path, name='FEAT', extra_starter=(), extra_engine=(), shells=True, zpad=1.5,
               vpad=-10., stfac=0.1):
    r"""A deck with 2 x 1 shells (part 1), a free node as rigid-body master, a TYPE7 and a
    TYPE25, a rigid wall, loads, functions, a skew, added mass and time histories

    The pad (part 2, one quadrilateral at ``z = zpad``, initial velocity ``vpad`` along z) is
    within the TYPE7 gap of the plate from the start and bounces off it; ``stfac`` is the
    stiffness factor of both interfaces, which with ``/DT/NODA/CST`` enter the nodal time step
    (mass added per node, :class:`~crashproof.explicit.from_radioss.NodalContactMassScaling`).
    """
    X = {1: (0, 0, 0), 2: (10, 0, 0), 3: (20, 0, 0), 4: (0, 10, 0), 5: (10, 10, 0),
         6: (20, 10, 0), 7: (5, 5, zpad), 8: (15, 5, zpad), 9: (30, 5, 0), 10: (10, 8, zpad),
         11: (5, 8, zpad)}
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
              '/SHELL/2', i10(3) + i10(7) + i10(8) + i10(10) + i10(11)]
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
          '/GRNOD/NODE/7', 'pad nodes', i10(7) + i10(8) + i10(10) + i10(11),
          '/INIVEL/TRA/2', 'pads', f20(0.) + f20(0.) + f20(vpad) + i10(7) + i10(0), f20(0.) + i10(0),
          '/SURF/PART/8', 'plate', i10(1),
          '/SURF/PART/9', 'pads', i10(2),
          '/INTER/TYPE7/1', 'pads on plate', i10(7) + i10(8) + i10(0) * 3 + ' ' * 10 + i10(0) * 4,
          f20(0.) * 3 + ' ' * 20 + i10(0) * 2, f20(0.) * 4 + i10(0) * 2,
          f20(stfac) + f20(0.1) + f20(0.) * 3, ' ' * 7 + '000' + ' ' * 20 + i10(0) + f20(0.) * 3,
          i10(0) * 2 + f20(0.) + i10(0) * 3 + f20(0.) + i10(0),
          '/INTER/TYPE25/2', 'self', i10(8) + i10(9) + i10(0) * 4 + ' ' * 10 + i10(1) + i10(1)
          + i10(0), i10(0) + ' ' * 10 + f20(0.) * 4, f20(0.) * 2 + i10(0) * 2 + f20(0.) * 2,
          f20(stfac) + f20(0.2) + f20(0.) * 3,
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
    r"""Objects built from a deck with most supported keywords, against the values written in it

    Blocks and defaults, boundary conditions (those of the rigid-body slaves dropped), loads,
    functions, initial velocities, added mass, rigid body, wall, interfaces and engine options."""
    from crashproof.explicit.shell4 import Shell4
    from crashproof.explicit.contact import Type7, Type25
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
    assert list(b1.elem_id) == [1, 2] and b1.elem_kind == 'SHELL' and list(b2.elem_id) == [3]
    assert any('N = 0' in n for n in info.notes)
    assert m.rot[[0, 1, 2, 3, 4, 5, 6, 7, 9, 10]].all() and not m.rot[8]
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
    assert len(m.walls) == 2 and m.walls[1] is info.walls[1] and m.walls[0] is info.noda_mass
    assert isinstance(info.interfaces[1], Type7) and isinstance(info.interfaces[2], Type25)
    ct7 = info.interfaces[1]
    assert ct7.fric == 0.1 and list(ct7.secondary_np) == [6, 7, 9, 10] and ct7.sec_surf is not None
    ct25 = info.interfaces[2]
    assert ct25.idel == 1 and ct25.iedge == 1 and ct25.fric == 0.2
    assert ct25.surf1.ns == 2 and ct25.surf2.ns == 1 and np.allclose(ct25.surf1.thick_np, 1.5)
    assert np.allclose(ct25.surf1.kseg_np, 210. * 1.5)
    # engine: end time, /TFILE, /DT/NODA/CST as mass scaling
    assert m.T == 0.05 and info.tfile == 0.01
    assert m.dt_factor == 0.8 and m.dt_min_target == 5e-3


def test_skew_bc(tmp_path):
    r"""A ``/BCS`` in a skew acts on the global dof of the skew axis (local `y` is global `x`)

    The rigid body is removed from the deck, because the conditions of its slaves are dropped; the
    ``/IMPVEL`` of the other slave is then kept too."""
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
    r"""Column layout of the time history, and a run with a closed energy balance

    The headers and the number of columns follow the ``/TH`` groups of the deck and the CSV file
    reads back equal. The energy balance stays within 2 % of the initial energy: 1.76 % in
    these ten increments, 0.42, 0.10 and 0.03 % at 1/2, 1/4 and 1/8 of the increment (second order). The pad bounces, and the part masses exclude the mass added by the mass scaling."""
    st = write_deck(str(tmp_path))
    m = build(st)
    # without the mass added per node for the contacts (/DT/NODA/CST), which raises the kinetic
    # energy of the moving pad (as in OpenRadioss): the energy balance below is that of the run
    m.walls.remove(m.radioss.noda_mass)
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
    written = ~np.all(np.isnan(rows), 0)
    assert np.isfinite(rows[:, written]).all()
    # energy balance: IE + KE + rotation + contact (elastic, friction, damping) + hourglass
    # - external work stays at the initial kinetic energy (error of second order: 1.76 %)
    E = rows[:, [1, 2, 8, 11, 12, 15]].sum(1) - rows[:, 9]
    assert np.abs(E - E[0]).max() < 0.02 * E[0]
    # the pad hits the plate and bounces: contact energy, z-momentum of the pad reversed
    assert rows[:, 11].max() > 0.2 * E[0] and rows[0, 36] < 0 < rows[-1, 36]
    # part masses without the mass added by /DT/NODA/CST (as OpenRadioss)
    assert np.isclose(rows[0, 28], 2 * 10 * 10 * 1.5 * 7.85e-6)
    # mass and added mass of the mass scaling
    assert rows[0, 17] > 0 and np.isclose(rows[0, 18], 100 * rows[0, 17] / float(s.mass.sum()))
    head, data = run_rad.read_csv(str(tmp_path / 'out.csv'))
    assert head == [x.strip() for x in hdr] and np.allclose(np.nan_to_num(data), np.nan_to_num(rows))


def test_th_node_order(tmp_path):
    r"""The nodes of a ``/TH/NODE`` group are written sorted by identifier, as OpenRadioss does"""
    # OpenRadioss writes the nodes of a /TH/NODE group sorted by identifier
    st = write_deck(str(tmp_path), extra_starter=['/TH/NODE/7', 'unsorted', 'D         ',
                                                  i10(9) + i10(0), i10(2) + i10(0)])
    m = build(st)
    h = run_rad.THWriter(m, CrashSolver(m)).header
    ids = [int(x.split()[1]) for x in h if x.startswith('unsorted')]
    assert ids == [2, 2, 2, 9, 9, 9]


INISHE_B = os.path.join(ROOT, 'verif', 'crash', 'initial', 'runs', 'inishe_plate_ish1', 'B')


@pytest.mark.skipif(not os.path.exists(os.path.join(INISHE_B, 'BT01.csv')),
                    reason='OpenRadioss run of the /INISHE plate not available')
def test_inishe_through_builder():
    r"""Plate with ``/INISHE/STRS_F`` initial stresses against its OpenRadioss run up to `t` of 0.2

    The initial internal energy and its history agree to 1e-5, the kinetic energy to 1e-4 (largest
    difference over the largest value). Skipped without the stored run."""
    # deck B of verif/crash/initial/inishe_plate.py: /INISHE/STRS_F cards of a bent plate
    st = os.path.join(INISHE_B, 'B_0000.rad')
    m = build(st)
    assert m.radioss.initial_state is not None and len(m.radioss.initial_state.thick) == 8
    hdr, rows, s = run_rad.run(st, verbose=False, model=m, t_end=0.2)
    ho, do = run_rad.read_csv(os.path.join(INISHE_B, 'BT01.csv'))
    # initial internal energy of the pre-stress (OpenRadioss 6.86763) and its history to t = 0.2
    assert np.isclose(rows[0][1], do[0, 1], rtol=1e-5)
    res = {h.strip(): d for _, h, d, _ in run_rad.compare((ho, do[do[:, 0] <= 0.2]),
                                                          (hdr, np.array(rows)), quiet=True)}
    assert res['INTERNAL ENERGY'] < 1e-5 and res['KINETIC ENERGY'] < 1e-4


@pytest.mark.skipif(not os.path.exists(os.path.join(PLATE, 'PLATET01.csv')),
                    reason='OpenRadioss time history of the plate not available')
def test_plate_against_openradioss():
    r"""Clamped plate against its OpenRadioss time history (latest-20260615)

    Internal, kinetic, rotational and hourglass energies, external work and the displacement `z` of
    the centre agree to 2e-5 (largest difference over the largest value). Skipped without the stored
    run."""
    st = os.path.join(PLATE, 'PLATE_0000.rad')
    hdr, rows, s = run_rad.run(st, verbose=False)
    ho, do = run_rad.read_csv(os.path.join(PLATE, 'PLATET01.csv'))
    res = {j: d for j, _, d, _ in run_rad.compare((ho, do), (hdr, np.array(rows)), quiet=True)}
    # internal, kinetic, rotation and hourglass energies, external work, centre displacement z
    for j in (1, 2, 8, 9, 12, 25):
        assert res[j] < 2e-5, (j, res[j])


def test_unsupported(tmp_path):
    r"""An unsupported keyword and a degenerate 4-node shell raise ``NotImplementedError``

    With ``strict=False`` the keyword (``/QUAD``) is listed in ``unsupported`` instead."""
    st = write_deck(str(tmp_path), extra_starter=['/QUAD/3', i10(1) + i10(1) + i10(2) + i10(5)
                                                  + i10(4)])
    with pytest.raises(NotImplementedError, match='/QUAD'):
        build(st)
    m = build(st, strict=False)
    assert any('/QUAD' in u for u in m.radioss.unsupported)
    # a triangle written as a /SHELL (n3 = n4): not a valid Shell4 element
    st = write_deck(str(tmp_path), name='DEG')
    txt = open(st).read()
    open(st, 'w').write(txt.replace(i10(3) + i10(7) + i10(8) + i10(10) + i10(11),
                                    i10(3) + i10(7) + i10(8) + i10(10) + i10(10)))
    with pytest.raises(NotImplementedError, match='degenerate'):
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
    r"""``Idel`` of TYPE25: the contact with a segment ends when its element is eroded

    With ``Idel`` 1 the contact force is exactly zero after the element under the pad is eroded;
    with 0 it stays above half its first value, and is not zero after the pad itself is eroded."""
    from crashproof.explicit.contact import Surface, Type25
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


# ---------------------------------------------------------------------------------------------
# layered shells, thick shells, tabulated plasticity and failure (decks run with OpenRadioss
# latest-20260615; histories thinned to every tenth row in tests/data/radioss)
DATA = os.path.join(ROOT, 'tests', 'data', 'radioss')
FAIL_RUNS = os.path.join(ROOT, 'verif', 'crash', 'failure', 'runs')
COMP_RUNS = os.path.join(ROOT, 'verif', 'crash', 'composite', 'runs')


def _against(st, csv_path, **kw):
    hdr, rows, s = run_rad.run(st, verbose=False, **kw)
    res = run_rad.compare(run_rad.read_csv(csv_path), (hdr, np.array(rows)), quiet=True)
    return {h.strip(): d for _, h, d, _ in res}, s


def test_sh_sandw_thickness_and_tshell(tmp_path):
    r"""Sandwich shell (``/PROP/SH_SANDW``) and thick shell (``/PROP/TSHELL``) against OpenRadioss

    Mapping of the layers (scaled to the total thickness) and of the section. Internal energy and
    external work agree with the stored histories to 1e-5 (sandwich) and 2e-4 (thick shell,
    aluminium membrane). ``Isolid`` 14 and ``/PENTA6`` raise ``NotImplementedError``."""
    from crashproof.explicit.composite import LayeredSection, TsaiWuCompSh
    from crashproof.explicit.tshell import TShell8
    # /PROP/SH_SANDW, four /MAT/COMPSH layers of 0.25 with Thick 2: OpenRadioss scales the layers
    m = build(os.path.join(DATA, 'SANDWTHICK2_0000.rad'))
    b = m.blocks[0]
    assert isinstance(b.material, LayeredSection) and b.material.N == 4
    assert isinstance(b.material.plies[0].material, TsaiWuCompSh) and np.allclose(b.t0, 2.)
    res, _ = _against(os.path.join(DATA, 'SANDWTHICK2_0000.rad'), os.path.join(DATA, 'SANDWTHICK2T01.csv'),
                      model=m)
    assert res['INTERNAL ENERGY'] < 1e-5 and res['EXTERNAL WORK'] < 1e-5
    # /PROP/TSHELL (Isolid 15, Inpts 5) with /MAT/PLAS_JOHNS: aluminium membrane
    m = build(os.path.join(DATA, 'AL_MEMBRANE_0000.rad'))
    assert isinstance(m.blocks[0], TShell8) and m.blocks[0].N == 5
    res, _ = _against(os.path.join(DATA, 'AL_MEMBRANE_0000.rad'), os.path.join(DATA, 'AL_MEMBRANET01.csv'),
                      model=m)
    assert res['INTERNAL ENERGY'] < 2e-4 and res['EXTERNAL WORK'] < 2e-4
    # Isolid 14 and /PENTA6 raise; layered property with a non-law-25 layer raises
    txt = open(os.path.join(DATA, 'AL_MEMBRANE_0000.rad')).read()
    lines = txt.split('\n')
    k = lines.index('/PROP/TSHELL/1') + 2
    lines[k] = '%10d' % 14 + lines[k][10:]
    p = tmp_path / 'T14_0000.rad'
    p.write_text('\n'.join(lines))
    with pytest.raises(NotImplementedError, match='Isolid = 14'):
        build(str(p))
    p = tmp_path / 'P6_0000.rad'
    p.write_text(txt.replace('/END', '/PENTA6/1\n' + i10(99) + i10(1) * 6 + '\n/END'))
    with pytest.raises(NotImplementedError, match='PENTA6'):
        build(str(p))


@pytest.mark.skipif(not os.path.exists(os.path.join(COMP_RUNS, 'shear_lam', 'SHEAR_LAMT01.csv')),
                    reason='LAW25 runs not available')
def test_sh_comp_law25():
    r"""Composite shell with ``/MAT/LAW25`` in shear against its OpenRadioss run

    Internal energy and external work agree to 1e-5 (largest difference over the largest value).
    Skipped without the stored run."""
    st = os.path.join(COMP_RUNS, 'shear_lam', 'SHEAR_LAM_0000.rad')
    res, s = _against(st, os.path.join(COMP_RUNS, 'shear_lam', 'SHEAR_LAMT01.csv'))
    assert res['INTERNAL ENERGY'] < 1e-5 and res['EXTERNAL WORK'] < 1e-5


@pytest.mark.skipif(not os.path.exists(os.path.join(FAIL_RUNS, 'cockcroft', 'COCKCROFTT01.csv')),
                    reason='failure runs not available')
def test_fail_and_plas_tab():
    r"""Cockcroft-Latham failure against OpenRadioss; mapping of ``/MAT/PLAS_TAB`` with ``/FAIL/TAB``

    The internal energy agrees to 1e-3 (largest difference over the largest value) and an element is
    deleted. For the tabulated case only the converted parameters are checked. Skipped without the
    stored runs."""
    from crashproof.explicit.failure import FailureMaterial, CockcroftLathamFailure, TabulatedFailure
    from crashproof.explicit.tabulated import TabulatedJ2PlaneStress
    st = os.path.join(FAIL_RUNS, 'cockcroft', 'COCKCROFT_0000.rad')
    m = build(st)
    b = m.blocks[0]
    assert isinstance(b.material, FailureMaterial) and b._pass_charlen
    assert isinstance(b.material.criteria[0], CockcroftLathamFailure)
    res, s = _against(st, os.path.join(FAIL_RUNS, 'cockcroft', 'COCKCROFTT01.csv'), model=m)
    assert res['INTERNAL ENERGY'] < 1e-3 and not bool(b.active.all())    # failed and deleted
    # /MAT/PLAS_TAB with the old /FAIL/TAB, converted as the starter does
    d = os.path.join(FAIL_RUNS, 'elem_samp')
    m = build(os.path.join(d, '1ELEM_SAMP_0000.rad'), strict=False)
    mat = m.blocks[0].material
    assert isinstance(mat.material, TabulatedJ2PlaneStress)
    c = mat.criteria[0]
    assert isinstance(c, TabulatedFailure) and c.rates == [1e-5, 0.5] and c.ifail_sh == 2
    assert c.dcrit == 1.1 and np.isclose(c.pthk, 1 - 1e-6) and c.size_fn is not None


def test_plas_tab_wave_speed_and_failure_cycle():
    r"""/MAT/PLAS_TAB shells take the wave speed `\sqrt{E/((1-\nu^2)\rho)}` (OpenRadioss law
    36): the first increment is that of OpenRadioss (1.462739e-6 s) and the tension failure
    strains of the single QEPH element act at its cycle (first point failed at 1225)."""
    import math
    d = os.path.join(FAIL_RUNS, 'tab_tension')
    m = build(os.path.join(d, 'TABTENSION_0000.rad'))
    b = m.blocks[0]
    assert abs(b.wave_speed - math.sqrt(210000. / (0.91 * 7.85e-9))) < 1e-9 * b.wave_speed
    s = solver_from_radioss(m)
    s.step()
    assert abs(s.dt_prev / 1.462739e-6 - 1.) < 1e-6
    while not bool((b.off < 1).any()) and s.inc < 1300:
        s.step()
    assert s.inc == 1225


def test_noda_cst_contact_mass(tmp_path):
    r"""/DT/NODA/CST with contacts: the hook adds mass only at nodes of the interfaces

    The mass is added while the pad is in contact. On this deck OpenRadioss
    (``runs/fextorch_verif/from_radioss/feat3``) reports an added mass of 0.0402 at the start
    (elements) and 0.0617 after the impact, i.e. 0.0215 for the interfaces; crashproof 0.0426 (per
    element) and 0.0160."""
    st = write_deck(str(tmp_path))
    m = build(st)
    hook = m.radioss.noda_mass
    s = solver_from_radioss(m)
    m0 = s.mass.clone()
    while s.t < m.T * (1 - 1e-12):
        s.step()
    added = hook.added
    assert 0.012 < float(added.sum()) < 0.025
    assert torch.allclose(s.mass, m0 + added)
    inter = set()
    for c in m.contacts:
        for p in c.passes:
            inter |= set(p.sec.reshape(-1).tolist()) | set(p.main.reshape(-1).tolist())
    assert set(torch.nonzero(added).reshape(-1).tolist()) <= inter


@pytest.mark.parametrize('ishell', [24, 1])
def test_idrill_mapping(tmp_path, ishell):
    """Idrill = 1: the drilling rotations of Zhu and Zacharia for QEPH by default (a note)

    drilling=1. maps it to the Abaqus/Explicit drilling penalty (a note), drilling='off' leaves
    it out (an error with strict); ignored for Ishell 1 and 4 with a note, as OpenRadioss does
    (its starter warning 854)."""
    sys.path.insert(0, os.path.join(ROOT, 'verif', 'crash', 'shell4'))
    from radrun import write_deck as rad_deck
    X = np.array([[0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0.]])
    rad_deck(str(tmp_path), 'DRL', X, [[0, 1, 2, 3]], dict(rho=7.85e-6, E=210., nu=0.3),
             dict(ishell=ishell, N=5, t=1., idrill=1), bcs=[('111 111', [0, 3])], T=0.01)
    st = os.path.join(str(tmp_path), 'DRL_0000.rad')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RadiossWarning)
        if ishell == 24:
            m = model_from_radioss(st)
            assert m.blocks[0].zhu and m.blocks[0].drilling == 0.
            assert any('Zhu and Zacharia' in n for n in m.radioss.notes)
            with pytest.raises(NotImplementedError):
                model_from_radioss(st, drilling='off')
            m = model_from_radioss(st, drilling=1.)
            assert m.blocks[0].drilling == 1. and not m.blocks[0].zhu
            assert any('Idrill = 1 modelled by the drilling penalty' in n for n in m.radioss.notes)
        else:
            m = model_from_radioss(st)
            assert m.blocks[0].drilling == 0.
            assert any('Idrill = 1 ignored' in n for n in m.radioss.notes)
