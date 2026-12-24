r"""Compiled blocks, contacts and constraints after a restart or a hand-over.

- **Restart.** A compiled run continued from a restart file equals the uninterrupted compiled run
  bit for bit on the CPU (every entry of the state, as ``test_restart.py`` for torch), for the
  compiled shells, solids, cohesive elements, TYPE25 contact, rigid bodies and ties. On CUDA: to
  round-off, with the deterministic sums switched on for this file (without them two uninterrupted
  runs of the TYPE25 cases differ by up to 1e-8).
- A torch file continued with compiled blocks and contacts; a file with a compiled contact is
  refused by a torch model.
- **Hand-over.** :func:`~crashproof.explicit.initial_state.initial_accelerations` leaves the element
  energies on the memory of the kernels: ``ALLIE`` of the compiled run equals that of torch.
- Elements deleted by :class:`~crashproof.explicit.failure.TimeStepErosion` carry no force in the
  compiled blocks.
"""
import os
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for d in (os.path.join('verif', 'crash', 'fused'), os.path.join('verif', 'crash', 'shell4'), 'tests'):
    sys.path.insert(0, os.path.join(ROOT, d))

check_solid = pytest.importorskip('check_solid')
check_composite = pytest.importorskip('check_composite')
check_shell_fail = pytest.importorskip('check_shell_fail')
check_shell3 = pytest.importorskip('check_shell3_aniso')
check_foam = pytest.importorskip('check_foam')
import test_fused_contact as tfc  # noqa: E402
import test_fused_rigid as tfr  # noqa: E402
import test_fused_tied as tft  # noqa: E402
import test_handover_type25 as th  # noqa: E402
from test_restart import _compare  # noqa: E402
from crashproof.explicit.determinism import set_deterministic  # noqa: E402
from crashproof.explicit.failure import TimeStepErosion  # noqa: E402
from crashproof.explicit.fused_contact import FusedType25, fuse_contacts  # noqa: E402
from crashproof.explicit.fused_shell import fuse_model  # noqa: E402
from crashproof.explicit.handover import apply_state, state_from_solver  # noqa: E402
from crashproof.explicit.restart import load_restart, save_restart  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='no CUDA device')
DEVICES = ['cpu', pytest.param('cuda', marks=cuda)]


@pytest.fixture(autouse=True)
def _deterministic():
    r"""Reproducible scatter sums on CUDA (no effect on the CPU)"""
    prev = set_deterministic(True)
    yield
    set_deterministic(prev)


def _shell(name, opts=None):
    return lambda fused: check_composite.check_cases.build(check_composite.check_cases.ALL[name], fused, opts)[0]


def _layered(name):
    base, sname, opts = check_composite.CASES[name]
    return _shell(base, dict(opts, mat=check_composite._sec(sname)))


def _shell_fail(name):
    c, mk = check_shell_fail.CASES[name]
    return lambda fused: check_shell_fail.cc.build(c, fused, dict(mat=mk()))[0]


def _new(name):
    def mk(fused):
        m = check_shell3.build(name)
        if fused:
            assert fuse_model(m, strict=True) == len(m.blocks)
        return m
    return mk


def _pressed(shell):
    def mk(fused):
        m, *_ = th.pressed(shell=shell, T=1e-3, v0=-2e3, kseg=th.K0, fric=0.2)
        if fused:
            assert fuse_model(m) == len(m.blocks) and fuse_contacts(m) == 1
        return m
    return mk


def _sheets(**kw):
    def mk(fused):
        m, ct, _ = tfc.case_sheets(**kw)
        if fused:
            assert fuse_contacts(m) == 1
        return m
    return mk


SOLIDS = ['cant_jc_phys_tan', 'h1_jcero', 'h1_jc_bvt', 'h1_nh', 'h1_duc', 'ts1_jc', 'ts1_jcero_bvt', 'tcant_jc',
          'tcant_nodal_jc', 't10blk_jc', 't10blk_jc_bvt', 'p6blk_jc', 'p6blk_nh', 'c1_mixed', 'dcb_el']
CASES = {k: check_solid.CASES[k] for k in SOLIDS}
CASES.update({
    'shell_qeph_j2': _shell('qal_plate_impulse'), 'shell_bt_j2': _shell('al_plate_impulse'),
    'shell_qeph_drill': _shell('q_free_hourglass_warp_wz', dict(drilling=1.)),
    'shell_qeph_zhu': _shell('q_free_hourglass_warp_wz', dict(drilling_model='zhu')),
    'shell_qeph_layers': _layered('qal_plate_impulse/tw'), 'shell_bt_layers': _layered('al_plate_impulse/tw+drill'),
    'shell_qeph_fail': _shell_fail('q_fmulti'), 'shell_bt_ductile': _shell_fail('b_duc_th'),
    'type25_solid': _pressed(False), 'type25_shell': _pressed(True),
    'type25_sheets': _sheets(), 'type25_sheets_idel': _sheets(idel=2, istf=4, seed=5),
    'type25_sheets_shift': _sheets(penetration_jump='shift', seed=8),
    'tied_impact': lambda fused: (tft._fuse_all if fused else (lambda m: m))(tft.tied_model('type25')[0]),
    'rigid_tube': lambda fused: tfr._tube(),
    'shell3_fail': _new('t_fmulti'), 'shell3_dtdel': _new('t_jc+dtdel'), 'shell3_layers': _new('t_tsai_wu'),
    'shell_mixed': _new('m_ftab3'), 'shell_qeph_b89': _new('q_b89_multi'), 'shell_bt_hill': _new('b_hill_rate'),
    'foam_h8': check_foam.CASES['h_f0rate'], 'foam_h8_hys': check_foam.CASES['box_f4'],
    'honeycomb_axes': check_foam.CASES['box_cglob'], 'honeycomb_t4': check_foam.CASES['t_cfail'],
})


def _run(s, n):
    for _ in range(n):
        if s.t < s.model.T * (1 - 1e-12):
            s.step()
    return s


def _restarted(mk, n1, n2, path, **kw):
    r"""The uninterrupted run and the run continued from a file written after ``n1`` increments"""
    a = _run(CrashSolver(mk(), **kw), n2)
    b = _run(CrashSolver(mk(), **kw), n1)
    save_restart(b, path)
    c = CrashSolver(mk(), **kw)
    load_restart(c, path)
    assert c.inc == b.inc and c.t == b.t
    _run(c, n2 - n1)
    assert c.inc == a.inc > n1
    return a, b, c


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('name', sorted(CASES))
def test_restart_compiled(name, device, tmp_path):
    r"""A compiled run continued from a restart file against the uninterrupted compiled run, for all
    compiled blocks, contacts and constraints of ``CASES``.

    CPU: every entry of the state is equal bit for bit. CUDA, with deterministic sums: displacements
    to 1e-10 of the largest one, ``ALLIE`` to 1e-9 relative."""
    mk = lambda: CASES[name](True)
    n1, n2 = (40, 100) if name in ('tied_impact', 'rigid_tube') else (75, 200)
    kinds = [type(b).__name__ for b in mk().blocks + mk().contacts]
    assert any(k.startswith('Fused') for k in kinds), kinds
    a, b, c = _restarted(mk, n1, n2, str(tmp_path / 'r.rst'), device=device, device_time=False)
    assert float((a.u - b.u).abs().max()) > 1e-3 * float(a.u.abs().max())     # the run moves on
    if device == 'cpu':
        _compare(a, c)
    else:
        assert torch.equal(a.u, c.u) or float((a.u - c.u).abs().max()) < 1e-10 * float(a.u.abs().max())
        assert c.E['ALLIE'] == pytest.approx(a.E['ALLIE'], rel=1e-9)


@pytest.mark.parametrize('graph', [False, pytest.param(True, marks=cuda)])
@pytest.mark.parametrize('name', ['tied_impact', 'rigid_tube'])
def test_restart_device_time(name, graph, tmp_path):
    r"""Restart of the tie and rigid-body cases with the time kept on the device: equal
    displacements on the CPU, 1e-10 of the largest one with the CUDA graph.

    The time agrees to 1e-13 and ``ALLIE`` to 1e-9 relative; the CUDA graph is replayed after the
    restart."""
    kw = dict(device='cuda' if graph else 'cpu', device_time=True, cuda_graph=graph)
    a, b, c = _restarted(lambda: CASES[name](True), 40, 100, str(tmp_path / 'r.rst'), **kw)
    assert float((a.u - c.u).abs().max()) <= (1e-10 if graph else 0.) * float(a.u.abs().max())
    assert c.t == pytest.approx(a.t, rel=1e-13) and c.E['ALLIE'] == pytest.approx(a.E['ALLIE'], rel=1e-9)
    if graph:
        assert c._graph.replays > 0


@pytest.mark.parametrize('name', ['cant_jc_phys_tan', 't1_jc_bvt', 'shell_bt_j2', 'type25_shell'])
def test_torch_file_into_compiled(name, tmp_path):
    r"""A restart file of a torch run continued with compiled blocks and contacts equals the
    uninterrupted compiled run after 120 increments.

    Time to 1e-12, displacements to 1e-9 of the largest one, energies to 1e-9 relative."""
    mk = CASES.get(name) or check_solid.CASES[name]
    ref = _run(CrashSolver(mk(True)), 120)
    a = _run(CrashSolver(mk(False)), 60)
    save_restart(a, str(tmp_path / 't.rst'))
    c = CrashSolver(mk(True))
    load_restart(c, str(tmp_path / 't.rst'))
    _run(c, 60)
    assert c.t == pytest.approx(ref.t, rel=1e-12)
    assert float((c.u - ref.u).abs().max()) < 1e-9 * float(ref.u.abs().max())
    for k in ('ALLIE', 'ALLKE', 'ALLCT'):
        assert c.E[k] == pytest.approx(ref.E[k], rel=1e-9, abs=1e-12 * ref.E['ALLKE'])


def test_torch_restart_with_ties_and_contact(tmp_path):
    r"""The cached list of the ties of the contact masses is no state (the file could not be read)"""
    a, b, c = _restarted(lambda: tft.tied_model('type25')[0], 10, 25, str(tmp_path / 'r.rst'))
    _compare(a, c)


def test_initial_thickness_is_not_overwritten():
    r"""The compiled shells update the thickness in place: not the input of the block"""
    s = CrashSolver(CASES['shell_bt_layers'](True))
    b = s.model.blocks[0]
    assert b.thk.data_ptr() != torch.as_tensor(b.t0).data_ptr()


def test_compiled_contact_file_into_torch_is_refused(tmp_path):
    r"""Loading a restart file with a compiled contact into a torch model raises ``ValueError``."""
    a = _run(CrashSolver(CASES['type25_shell'](True)), 5)
    save_restart(a, str(tmp_path / 'c.rst'))
    with pytest.raises(ValueError, match='compiled in the file'):
        load_restart(CrashSolver(CASES['type25_shell'](False)), str(tmp_path / 'c.rst'))


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('shell', [False, True], ids=['solid', 'shell'])
def test_handover_energy_of_compiled_blocks(shell, device):
    r"""After a hand-over the energies of the compiled run equal those of the torch run at the start
    and after 30 increments (1e-9 relative).

    The element energies stay on the memory of the kernels, so ``ALLIE`` follows the motion."""
    s0 = CrashSolver(th.pressed(shell=shell, T=6e-6)[0])
    s0.run()
    st = state_from_solver(s0)
    out = []
    for fused in (False, True):
        m, ct, _, _ = th.pressed(shell=shell, load=0.5 * th.F, T=4e-6)
        apply_state(m, st)
        if fused:
            assert fuse_model(m) == len(m.blocks) and fuse_contacts(m) == 1 and type(ct) is FusedType25
        s = CrashSolver(m, device=device)
        for b in m.blocks:
            if fused:       # the energy is still the tensor of the kernel
                assert any(b.eint.data_ptr() == t.data_ptr() for t in b._T if t.numel())
        e0 = s.E['ALLIE']
        _run(s, 30)
        out.append((e0, s.E['ALLIE'], s.E['ALLKE'], s.E['ALLCT'], sum(float(b.eint.sum()) for b in m.blocks)))
    ref, got = out
    assert ref[0] > 0. and abs(ref[1] / ref[0] - 1.) > 1e-3
    for x, y in zip(got, ref):
        assert x == pytest.approx(y, rel=1e-9)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('name', ['tcant_el', 'shell_dist', 'qeph_dist'])
def test_time_step_erosion_reaches_the_kernel(name, device):
    r"""The deleted elements carry no force in the kernels and no longer limit the time step"""
    mk = {'shell_dist': _shell('al_plate_impulse_dist'), 'qeph_dist': _shell('qal_plate_impulse_dist')}.get(
        name) or check_solid.CASES[name]
    out = []
    for fused in (False, True):
        s = _run(CrashSolver(mk(fused), device=device if fused else 'cpu'), 20)
        b = s.model.blocks[0]
        ptr = b.active.data_ptr()
        dte = b.stable_dt_current(s).clone()
        er = TimeStepErosion(0.5 * float(dte.min() + dte.max()), fscale=1.)
        er(s)
        dead = ~b.active
        assert 0 < int(dead.sum()) == sum(er.deleted.values()) < len(dead)
        # the memory of the kernel, and the smallest time step of the elements left (before the erosion
        # a deleted element had it)
        assert b.active.data_ptr() == ptr and b.active.device.type == s.dev.type
        d1 = b.stable_dt_current(s)
        assert bool(torch.isinf(d1[dead]).all()) and int(torch.argmin(dte)) in torch.nonzero(dead).reshape(-1).tolist()
        dt0 = s.model.dt_factor * float(dte.min())
        s.step()
        assert s.dt > 1.001 * dt0 or s.nodal_dt is not None
        e_dead = b.eint[dead].clone()
        _run(s, 19)
        assert torch.equal(b.eint[dead], e_dead)
        assert int((~b.active).sum()) >= int(dead.sum())
        out.append((s.u.cpu().clone(), b.active.cpu().clone(), float(s.t)))
    assert torch.equal(out[0][1], out[1][1])
    assert out[1][2] == pytest.approx(out[0][2], rel=1e-10)
    assert float((out[0][0] - out[1][0]).abs().max()) < (1e-10 if device == 'cpu' else 1e-9) * float(out[0][0].abs().max())
