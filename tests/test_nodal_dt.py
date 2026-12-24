r"""Nodal time step of OpenRadioss with contact interfaces (:mod:`crashproof.explicit.nodal_dt`)

Reference: the OpenRadioss runs of ``verif/crash/nodal_dt`` (decks, ``TIME STEP`` of the T01
file at t = 0, cycle-0 line of the engine listing and the starter's nodal estimates in
``or_dt.txt``).
"""
import csv
import math
import os
import warnings

import numpy as np
import pytest
import torch

from crashproof.explicit.from_radioss import model_from_radioss
from crashproof.explicit.solver import CrashSolver

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(ROOT, 'verif', 'crash', 'nodal_dt', 'runs')
CASES = ['qeph_uniform', 'qeph_nu045', 'qeph_noint', 'qeph_graded', 'qeph_rbody', 'ish1_uniform', 'ish1_rbody']


def _model(case, **kw):
    d = os.path.join(RUNS, case)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return model_from_radioss(os.path.join(d, case.upper() + '_0000.rad'),
                                  os.path.join(d, case.upper() + '_0001.rad'), **kw)


def _or(case):
    d = os.path.join(RUNS, case)
    with open(os.path.join(d, case.upper() + 'T01.csv')) as f:
        r = csv.reader(f)
        head = next(r)
        row = next(r)
    dt = float(row[head.index('TIME STEP')])
    lines = [x for x in open(os.path.join(d, 'or_dt.txt')).read().splitlines() if not x.startswith('#')]
    cyc = lines[0].split()
    est = {int(a): float(b) for a, b in (x.split() for x in lines[1:])}
    return dt, cyc[3], int(cyc[4]), est


@pytest.mark.parametrize('case', CASES)
def test_initial_time_step_against_openradioss(case):
    r"""Initial increment and the kind of entity that sets it (``NODE`` / ``SHELL``) as the engine
    of OpenRadioss; the T01 file has seven digits"""
    dt_or, kind, ident, _ = _or(case)
    m = _model(case)
    assert m.dt_nodal == (None if case == 'qeph_noint' else 'interface')
    s = CrashSolver(m)
    assert abs(s.dt / dt_or - 1.) < 2e-6, (s.dt, dt_or)
    dt_el = m.dt_factor * s.dt_elem
    if kind == 'NODE':
        assert s.dt < dt_el * (1. - 1e-3)
        # the node OpenRadioss names (node i has the identifier i + 1; ties on uniform meshes)
        mains = [r.master for r in m.rigid]
        if ident - 1 in mains:
            assert s.nodal_dt.node == ident - 1
        else:
            k = s.nodal_dt.stiffness(s, [b.stable_dt() for b in m.blocks])
            dtn = math.sqrt(2. * float(s.mass[ident - 1]) / float(k[ident - 1]))
            assert abs(dtn / s.nodal_dt.dt_node - 1.) < 1e-12
    else:
        assert abs(s.dt / dt_el - 1.) < 1e-12
        assert s.nodal_dt is None or m.dt_factor * s.nodal_dt.dt_node >= s.dt * (1. - 1e-12)


def test_qeph_element_stiffness_is_additive():
    r"""Graded QEPH mesh: `\sqrt{2 m_i / k_i}` with `k_i = \sum_e 2 m_{e,i} / ((1 - \nu^2)
    \Delta t_e^2)` equals the starter's nodal estimate of every node"""
    _, _, _, est = _or('qeph_graded')
    m = _model('qeph_graded')
    s = CrashSolver(m)
    k = s.nodal_dt.stiffness(s, [b.stable_dt() for b in m.blocks])
    dtn = torch.sqrt(2. * s.mass / k).numpy()
    assert len(est) == m.nn
    for nid, v in est.items():
        # 5e-14 with the element time steps of the starter listing; ours of QEPH agree to 3e-8
        assert abs(dtn[nid - 1] / v - 1.) < 1e-7, (nid, dtn[nid - 1], v)


def test_rigid_body_main_node():
    r"""Rigid body: ``sqrt(2 M / sum k_s)`` at the main node (secondaries not checked); the
    starter's estimate at the main node (rotational check) is not what the engine applies"""
    dt_or, kind, ident, est = _or('qeph_rbody')
    m = _model('qeph_rbody')
    s = CrashSolver(m)
    r = m.rigid[0]
    k = s.nodal_dt.stiffness(s, [b.stable_dt() for b in m.blocks])
    expect = math.sqrt(2. * r.M / float(k[torch.as_tensor(r.slaves)].sum()))
    assert abs(s.nodal_dt.dt_node / expect - 1.) < 1e-12
    assert s.nodal_dt.node == r.master and kind == 'NODE' and ident == r.master + 1
    assert est[ident] < 0.2 * s.nodal_dt.dt_node


def test_without_nodal_mode_the_element_time_step_stays():
    r"""With ``dt_nodal`` ``None`` the increment is the element time step times its factor, exactly"""
    m = _model('qeph_uniform')
    m.dt_nodal = None
    s = CrashSolver(m)
    assert s.nodal_dt is None
    assert s.dt == m.dt_factor * s.dt_elem
    s.step()
    assert s.dt == m.dt_factor * s.dt_elem


class _Stiff:
    r"""Contact stand-in that only reports a nodal stiffness"""

    def __init__(self, k):
        self.k = k

    def setup(self, solver):
        pass

    def forces(self, solver, dt):
        pass

    energy = 0.

    def nodal_stiffness(self):
        return self.k


def test_interface_stiffness_enters_and_is_recomputed():
    r"""`k^c_i` of the interfaces is added to the element part; the increment follows it at the
    next step (also on the current element time steps)"""
    m = _model('qeph_uniform')
    m.contacts = []
    s0 = CrashSolver(m)
    k0 = s0.nodal_dt.stiffness(s0, [b.stable_dt() for b in m.blocks])
    i = 7                                                  # interior node
    kc = torch.zeros(m.nn, dtype=torch.float64)
    kc[i] = 3. * float(k0[i])
    m.contacts = [_Stiff(kc)]
    s = CrashSolver(m)
    expect = math.sqrt(2. * float(s.mass[i]) / (4. * float(k0[i])))
    assert abs(s.nodal_dt.dt_node / expect - 1.) < 1e-12 and s.nodal_dt.node == i
    assert abs(s.dt / (m.dt_factor * expect) - 1.) < 1e-12
    kc[i] = 0.
    s.step()
    assert abs(s.dt / s0.dt - 1.) < 1e-12


def test_fused_qeph_block_gives_the_same_time_step():
    r"""The compiled QEPH block is a :class:`ShellQEPH`: same nodal time step"""
    fs = pytest.importorskip('crashproof.explicit.fused_shell')
    m0, m1 = _model('qeph_uniform'), _model('qeph_uniform')
    try:
        fs.fuse_model(m1)
        s1 = CrashSolver(m1)
    except Exception as e:                                # no compiler available
        pytest.skip('fused shells unavailable: %s' % e)
    s0 = CrashSolver(m0)
    assert type(m1.blocks[0]).__name__ == 'FusedShellQEPH'
    assert abs(s1.dt / s0.dt - 1.) < 1e-14
    for _ in range(3):
        s0.step()
        s1.step()
    assert abs(s1.dt / s0.dt - 1.) < 1e-12
