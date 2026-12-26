r"""Time increments that fall towards zero: joints at common nodes, and the warning about a very short increment with its cause.

The time step of joints without mass is compared with the largest frequency of the assembled masses and springs, from a stiffness
matrix by central differences of the forces. The warning is checked in all ways to run a model."""
import json
import math
import os
import re
import sys
import warnings

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from crashproof.explicit import distributed as D  # noqa: E402
from crashproof.explicit.agent_output import AgentOutput  # noqa: E402
from crashproof.explicit.batch_models import BatchSolver  # noqa: E402
from crashproof.explicit.cohesive import BilinearTractionSeparation  # noqa: E402
from crashproof.explicit.cohesive_contact import CohesiveContact  # noqa: E402
from crashproof.explicit.contact import Surface, Type7  # noqa: E402
from crashproof.explicit.damping import RayleighDamping, add_damping  # noqa: E402
from crashproof.explicit.fastener import FastenerLaw, Fasteners  # noqa: E402
from crashproof.explicit.fused_shell import fuse_model  # noqa: E402
from crashproof.explicit.hex8r import ElasticSolid, Hex8R  # noqa: E402
from crashproof.explicit.model import Amplitude, CrashModel, Prescribed  # noqa: E402
from crashproof.explicit.plane_stress import ElasticPlaneStress  # noqa: E402
from crashproof.explicit.restart import load_restart, save_restart  # noqa: E402
from crashproof.explicit.shell4 import Shell4  # noqa: E402
from crashproof.explicit.short_increment import SHORT, governing  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402
from crashproof.explicit.spring import Spring4, SpringLaw  # noqa: E402

F64 = dict(dtype=torch.float64)


def _plates():
    r"""Two plates of 2 x 2 squares of side 10, 2 apart: nodes and connectivities (lower, upper)"""
    X = np.array([[10. * i, 10. * j, z] for z in (0., 2.) for j in range(3) for i in range(3)])
    q = np.array([[0, 1, 4, 3], [1, 2, 5, 4], [3, 4, 7, 6], [4, 5, 8, 7]])
    return X, q, q + 9


def _joints(joint, order, c, n=1):
    r"""Point masses at the nodes of two plates, joined by ``joint`` and by springs with a dashpot from the upper nodes to ground"""
    X, lo, up = _plates()
    if joint == 'fasteners':
        J = Fasteners(np.array([[4., 4., 1.]]), [lo, up], FastenerLaw(800., 500., evolution='none'), radius=12.)
    else:                                                      # shifted: the springs are at main nodes with small weights too
        X[9:, :2] = 5. + 0.45 * (X[9:, :2] - 5.)
        J = CohesiveContact(up, lo, BilinearTractionSeparation(50., 100., 100., 1e6, 1e6), t_main=2., t_sec=2., dsearch=5., offset='main')
    S = [Spring4(np.stack((np.arange(9), np.roll(np.arange(9), 1)), 1), 0., SpringLaw(K=700., C=c)) for _ in range(n)]
    blocks = [J] + S if order == 'joint first' else S + [J]
    m = 1e-3 * (1. + 0.5 * np.arange(18) / 18.)
    return CrashModel(X0=X, blocks=blocks, added_mass=m, T=1., dt_factor=0.9)


def _omega(s):
    r"""Largest circular frequency of the masses and joints of the solver ``s``, from central differences of the joint forces"""
    n, h = 3 * s.nn, 1e-6
    u0, K = s.u.clone(), torch.zeros(n, n, **F64)

    def force(u):
        s.u = u
        s.fint.zero_()
        for b in s.model.blocks:
            b.forces(s, 1e-300)
        return s.fint.reshape(-1).clone()
    for k in range(n):
        e = torch.zeros(n, **F64)
        e[k] = h
        K[:, k] = (force(u0 + e.reshape(-1, 3)) - force(u0 - e.reshape(-1, 3))) / (2. * h)
    s.u = u0
    w = s.mass.repeat_interleave(3) ** -0.5
    return math.sqrt(float(torch.linalg.eigvalsh(w[:, None] * 0.5 * (K + K.T) * w[None]).max()))


@pytest.mark.parametrize('order', ['joint first', 'joint last'])
@pytest.mark.parametrize('joint', ['fasteners', 'cohesive'])
def test_joints_at_common_nodes_bound_the_frequency(joint, order):
    r"""The step of springs without mass and of fasteners or cohesive contacts at the same nodes, in both orders of the blocks, is below
    the critical one `2 / \omega_{max}` of the assembled system and above a fifth of it (a sum of bounds is not sharp)."""
    s = CrashSolver(_joints(joint, order, 0.))
    s.next_dt()
    d = s.dt_elem
    crit = 2. / _omega(CrashSolver(_joints(joint, order, 0.)))
    assert 0.2 * crit < d <= crit * (1. + 1e-6)                 # 1e-6: the difference quotient


@pytest.mark.parametrize('compiled', [False, True])
@pytest.mark.parametrize('order', ['joint first', 'joint last'])
@pytest.mark.parametrize('joint, light', [('fasteners', 4), ('cohesive', 2)])
def test_a_joint_counts_at_all_its_nodes(joint, light, order, compiled):
    r"""A light node held by a joint and by a spring of the same stiffness: the frequency is about `\sqrt 2` times that of each of them.
    The node is not one of the two nodes of the joint for output (``conn``), where alone the spring looked for it before."""
    def model(K):
        m = _joints(joint, order, 0.)
        X = np.vstack((m.X0, m.X0[light] + [0., 0., 30.]))
        am = np.append(m.added_mass, 1.)
        am[light] = 1e-7
        J = m.blocks[0 if order == 'joint first' else -1]
        S = Spring4(np.array([[light, 18]]), 0., SpringLaw(K=K))
        return CrashModel(X0=X, blocks=[J, S] if order == 'joint first' else [S, J], added_mass=am, T=1., dt_factor=0.9)
    K = _omega(CrashSolver(model(1e-9))) ** 2 * 1e-7
    m = model(K)
    if compiled:
        fuse_model(m)
    s = CrashSolver(m)
    assert light not in s.model.blocks[0 if order == 'joint first' else -1].conn
    s.next_dt()
    assert 0.5 < s.dt_elem * _omega(CrashSolver(model(K))) / 2. <= 1. + 1e-6


@pytest.mark.parametrize('compiled', [False, True])
@pytest.mark.parametrize('order', ['joint first', 'joint last'])
@pytest.mark.parametrize('joint', ['fasteners', 'cohesive'])
def test_joints_at_rest_keep_their_increment(joint, order, compiled):
    r"""Without motion every increment has the same length. Before, two joints with common nodes added their parts again in every
    increment, and with the dashpot 40 increments made it more than 10 times shorter."""
    m = _joints(joint, order, 0.05)
    if compiled:
        fuse_model(m)
    s = CrashSolver(m, device_time=compiled)
    H = []
    for _ in range(40):
        s.step()
        H.append(float(s.dt_prev))
    assert max(H[1:]) - min(H[1:]) <= 1e-12 * H[1]


def test_current_dt_gives_the_steps_of_the_increment():
    r"""``current_dt`` (deletion by time step) and the increment evaluate the same time steps, bit for bit"""
    s = CrashSolver(_joints('fasteners', 'joint last', 0.05))
    for _ in range(3):
        s.step()
    s.next_dt()
    a = {i: x.clone() for i, x in s._dt_last.items()}
    s.current_dt()
    assert all(torch.equal(a[i], s._dt_last[i]) for i in a)


# ------------------------------------------------------------------------------------------------
def _press(to=2e-5, n=2):
    r"""Column of ``n`` soft cubes of side 10; the top of the upper one is pressed to the fraction ``to`` of its height.
    The time step is `L / c` with `L` and `c^2` proportional to the volume: it falls as the square root of ``to``"""
    X = np.array([[x, y, z] for z in range(n + 1) for x, y in ((0, 0), (1, 0), (1, 1), (0, 1))], float) * 10.
    conn = np.arange(8)[None] + 4 * np.arange(n)[:, None]
    b = Hex8R(conn, ElasticSolid(10., 0., 1e-9), hourglass='viscous', time_step='current')
    b.part_id, b.elem_id = 7, 101 + np.arange(n)
    T = 40. * CrashSolver(CrashModel(X0=X, blocks=[Hex8R(conn, ElasticSolid(10., 0., 1e-9))], T=1.)).dt
    top = np.arange(4 * n, 4 * n + 4)
    pre = [Prescribed(np.arange(4 * n), (0, 1, 2)), Prescribed(top, (0, 1)),
           Prescribed(top, (2,), 'displacement', -10. * (1. - to), Amplitude('table', [0., T], [0., 1.]))]
    return CrashModel(X0=X, blocks=[b], prescribed=pre, T=T)


def _compiled(m):
    fuse_model(m)
    return m


def _run(s):
    r"""The warnings of a run about the increment"""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        s.run()
    return [str(x.message) for x in w if 'the time increment has fallen' in str(x.message)]


@pytest.mark.parametrize('way', ['torch', 'compiled', 'device'])
def test_warning_names_the_element(way):
    r"""One warning, with the part, the number of the element in the deck and what can be done; the state does not depend on it"""
    s = CrashSolver(_press() if way == 'torch' else _compiled(_press()), device_time=way == 'device')
    w = _run(s)
    assert len(w) == 1
    assert 'element 102 of part 7 (Hex8R)' in w[0] and 'TimeStepErosion' in w[0]
    g = s.short_increment
    assert (g['kind'], g['block'], g['element'], g['element_id']) == ('element', 0, 1, 102)
    assert g['dt'] < SHORT * g['dt_first'] and g['message'] == w[0]
    if way != 'device':                                        # there the host looks later
        assert g['governing_dt'] == pytest.approx(g['dt'], rel=1e-12)


def test_no_warning_above_the_limit():
    r"""An element pressed to 0.4 % of its height shortens the increment more than 10 times: no warning"""
    s = CrashSolver(_press(4e-3))
    assert _run(s) == [] and s.short_increment is None and s.dt < 0.1 * s._short.first


@pytest.mark.parametrize('device', [False, True])
def test_warning_of_one_design_of_a_batch(device):
    r"""The design with the pressed element warns, with its name, the other one does not"""
    s = BatchSolver([_compiled(_press(0.5)), _compiled(_press())], names=['soft', 'hard'], device_time=device)
    w = _run(s)
    assert len(w) == 1 and w[0].startswith('design hard: ') and 'element 102 of part 7' in w[0]
    assert s.views[0].short_increment is None and s.views[1].short_increment['element'] == 1


def test_warning_after_a_restart(tmp_path):
    r"""A continued run compares with the first increment of the whole run"""
    a = CrashSolver(_press())
    while a.dt > 0.05 * a._short.first and a.t < a.model.T:
        a.step()
    save_restart(a, str(tmp_path / 'r.pt'))
    b = CrashSolver(_press())
    load_restart(b, str(tmp_path / 'r.pt'))
    assert len(_run(b)) == 1 and b.short_increment['dt_first'] == a._short.first


def test_restart_at_a_very_short_increment(tmp_path):
    r"""Device-time mode, saved at an increment 50 times shorter than the first and continued: the run ends at the end time, although the
    host estimates from the increment how many increments may run before its next look"""
    a = CrashSolver(_compiled(_press()), device_time=True)
    while float(a.dt) > 0.02 * a._short.first and float(a.t) < a.model.T:
        a.step()
    save_restart(a, str(tmp_path / 'r.pt'))
    b = CrashSolver(_compiled(_press()), device_time=True)
    load_restart(b, str(tmp_path / 'r.pt'))
    a.run()
    b.run()
    assert float(b.t) == pytest.approx(b.model.T, rel=1e-12) and torch.equal(a.u, b.u)


def test_agent_output(tmp_path):
    r"""Event in ``events.jsonl`` and entry in ``summary.json``, both with the element"""
    s = CrashSolver(_press())
    out = AgentOutput(s, str(tmp_path / 'run'), hist_every=20, handle_signals=False)
    with out:
        _run(s)
    with open(tmp_path / 'run' / 'events.jsonl') as f:
        E = [q for q in map(json.loads, f) if q['type'] == 'short_increment']
    assert len(E) == 1 and E[0]['level'] == 'warning' and E[0]['data']['element_id'] == 102 and E[0]['data']['part'] == 'part 7 (Hex8R)'
    with open(tmp_path / 'run' / 'summary.json') as f:
        assert json.load(f)['dt']['short']['element_id'] == 102


def _job(rank, path):
    s = D.DistributedSolver(_press(n=4))
    w = _run(s)
    with open('%s/%d.json' % (path, rank), 'w') as f:
        json.dump([w, s.short_increment], f)


def test_warning_of_a_decomposed_run(tmp_path):
    r"""All processes find the same element, with its number in the whole block; process 0 warns"""
    D.spawn(_job, 2, (str(tmp_path),), threads=1)
    r = [json.load(open(str(tmp_path / ('%d.json' % k)))) for k in (0, 1)]
    assert [len(q[0]) for q in r] == [1, 0]
    assert r[0][1] == r[1][1] and r[0][1]['element'] == 3 and r[0][1]['element_id'] == 104


# ------------------------------------------------------------------------------------------------
def _drop(stfac=1., nodal=None, hook=None):
    r"""A light small plate pressed on a large one, with TYPE7"""
    X, lo, up = _plates()
    X[9:, :2] = 10. + 0.2 * (X[9:, :2] - 10.)
    X[9:, 2] = 1.
    mat = lambda: ElasticPlaneStress(210000., 0.3, 7.8e-9)
    A, B = Shell4(lo, 1., mat()), Shell4(up, 1., mat())
    c = Type7(np.arange(9, 18), Surface(lo, 1., 210000., 'lower'), gap_min=0.99, stfac=stfac, name='punch')
    m = CrashModel(X0=X, rot=np.ones(18, bool), blocks=[A, B], contacts=[c], prescribed=[Prescribed(np.arange(9), (0, 1, 2, 3, 4, 5))],
                   v0=np.where(np.arange(18)[:, None] > 8, [0., 0., -1e4], 0.), T=1e-4, **({'dt_nodal': nodal} if nodal else {}))
    if hook:
        add_damping(m, hook)
    return m


@pytest.mark.parametrize('nodal, kind', [(None, 'contact'), ('interface', 'node')])
def test_cause_contact(nodal, kind):
    r"""A stiff contact sets the increment: with its own time step, or in the nodal time step, with the part of its stiffness"""
    s = CrashSolver(_drop(1e3, nodal))
    while not s.model.contacts[0].npairs and s.t < s.model.T:
        s.step()
    s.next_dt()
    g = governing(s)
    assert g['kind'] == kind and 9 <= g['node'] < 18 and 'softer contact' in g['advice']
    assert g['dt'] == pytest.approx(s.dt, rel=1e-12)
    if kind == 'contact':
        assert g['contact'] == 'punch'
    else:
        assert g['block'] == 1 and re.search(r'(9\d|100) % of its stiffness from contacts', g['what'])


def test_cause_damping_and_joint():
    r"""Stiffness damping that shortens the increment is named with the element; springs without mass are named as a joint"""
    s = CrashSolver(_drop(hook=RayleighDamping(alpha=0., beta=1e-6)))
    for _ in range(3):
        s.step()
    g = governing(s)
    assert g['kind'] == 'element' and g['reduced_by'] == ['RayleighDamping'] and 'beta' in g['advice']
    s = CrashSolver(_joints('fasteners', 'joint last', 0.))
    s.step()
    assert governing(s)['kind'] == 'joint'
