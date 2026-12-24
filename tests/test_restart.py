"""Restart (:mod:`crashproof.explicit.restart`): a run continued from a restart file equals the
uninterrupted run bit for bit on CPU.

Every entry of the state (all tensors, arrays and numbers of the solver, the blocks, rigid bodies,
contacts, walls, AMS, damping and the extra objects) is compared with ``==`` after N2 increments
of the uninterrupted run and N1 + (N2 - N1) increments of the restarted one, in a new solver
built from the same input. Cases:

- a shell strip in self-contact-free bending with Rayleigh damping, a section, an arrest sensor
  and stop criteria driven by :class:`~crashproof.explicit.sensors.Controls` (self-contained);
- OpenRadioss decks read by ``model_from_radioss``: the QA deck ``box1_42`` (Johnson-Cook
  shells, rigid body, rigid wall), the TYPE25 sliding contact with friction of
  ``verif/crash/contact``, and an AMS plate of ``verif/crash/ams`` (skipped when absent).
"""
import os
import sys
import warnings

import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from crashproof.explicit.damping import RayleighDamping, add_damping  # noqa: E402
from crashproof.explicit.restart import RestartWriter, load_restart, save_restart, state_of  # noqa: E402
from crashproof.explicit.sections import Section, attach_sections  # noqa: E402
from crashproof.explicit.sensors import ArrestSensor, Controls, StopCriteria  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402


def _equal(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and a.shape == b.shape and a.dtype == b.dtype and \
            bool(torch.equal(a, b) or (a.is_floating_point() and torch.equal(torch.nan_to_num(a), torch.nan_to_num(b))
                                       and torch.equal(a.isnan(), b.isnan())))
    if isinstance(a, np.ndarray):
        return isinstance(b, np.ndarray) and a.shape == b.shape and np.array_equal(a, b, equal_nan=a.dtype.kind == 'f')
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_equal(a[k], b[k]) for k in a)
    if isinstance(a, float) and isinstance(b, float) and np.isnan(a) and np.isnan(b):
        return True
    return a == b


def _compare(s1, s2, extra1=None, extra2=None):
    a, b = state_of(s1, extra1), state_of(s2, extra2)
    assert a.keys() == b.keys()
    bad = [k for k in a if not _equal(a[k], b[k])]
    assert not bad, bad[:5]
    return len(a)


def _strip_case():
    from test_sections import model
    m, blk, X, conn, clamp, tip = model(P=(2e-3, 5e-4, 1e-4), T=0.2)
    add_damping(m, RayleighDamping(alpha=5., beta=1e-4))
    cut = np.nonzero(np.abs(X[:, 0] - 20.) < 1e-9)[0]
    sec = Section(cut, [(blk, np.nonzero(X[conn].mean(1)[:, 0] < 20.)[0])], iframe=11)
    attach_sections(m, [sec])
    s = CrashSolver(m)
    arr = ArrestSensor(tip[0], direction=(0, 0, 1), tdelay=0.05)
    stop = StopCriteria(emax=10., sensors=[arr])
    return s, Controls(s, [arr, sec, stop]), {'section': sec, 'arrest': arr, 'stop': stop}


def test_restart_strip_with_controls(tmp_path):
    r"""A shell strip restarted at increment 60 equals the uninterrupted run at increment 140.

    Every entry of the state is compared with ``==``, with Rayleigh damping, a section, an arrest
    sensor and stop criteria; the section history has the same length and the same last force."""
    n1, n2 = 60, 140
    s1, c1, e1 = _strip_case()
    for _ in range(n2):
        c1.step()
    s2, c2, e2 = _strip_case()
    for _ in range(n1):
        c2.step()
    fn = str(tmp_path / 'r.rst')
    extra = dict(e2, controls=c2)
    info = save_restart(s2, fn, extra)
    assert info['inc'] == n1
    s3, c3, e3 = _strip_case()
    load_restart(s3, fn, dict(e3, controls=c3))
    assert s3.inc == n1 and s3.t == s2.t
    for _ in range(n2 - n1):
        c3.step()
    n = _compare(s1, s3, dict(e1, controls=c1), dict(e3, controls=c3))
    assert n > 50
    assert e3['section'].history[-1][1]['F'].tolist() == e1['section'].history[-1][1]['F'].tolist()
    assert len(e3['section'].history) == len(e1['section'].history)


def test_restart_writer_and_strictness(tmp_path):
    r"""``RestartWriter`` with ``every=10, keep=2`` keeps the files of increments 20 and 30 out of
    35.

    A model with other blocks refuses the file with a ``ValueError``; with ``strict=False`` the load
    reports the missing entries."""
    s, c, e = _strip_case()
    w = RestartWriter(str(tmp_path / 'w_%04d.rst'), every=10, keep=2)
    c.items.append(w)
    for _ in range(35):
        c.step()
    assert [os.path.basename(f) for f in w.files] == ['w_0020.rst', 'w_0030.rst']
    assert not os.path.exists(str(tmp_path / 'w_0010.rst'))
    # a model with another number of blocks does not take the file
    from test_explicit_framework import Spring
    from crashproof.explicit.model import CrashModel
    other = CrashSolver(CrashModel(X0=np.zeros((2, 3)) + [[0, 0, 0], [1, 0, 0]],
                                   blocks=[Spring([[0, 1]], 1., 1., 0.1)]))
    with pytest.raises(ValueError):
        load_restart(other, w.files[-1])
    out = load_restart(other, w.files[-1], strict=False)
    assert out['missing']


def _deck_case(starter, engine, n1, n2):
    if not os.path.exists(starter):
        pytest.skip('deck not available: %s' % starter)
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'verif', 'crash'))
    import run_rad
    from crashproof.explicit.from_radioss import model_from_radioss

    def mk():
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            m = model_from_radioss(starter, engine, strict=False)
        return run_rad.solver_from_radioss(m)
    return mk


@pytest.mark.parametrize('case', ['box1_42', 'int25_slide', 'ams_plate'])
def test_restart_decks(case, tmp_path):
    r"""OpenRadioss decks restarted at increment 60 equal the uninterrupted run at increment 150.

    Every entry of the state is compared with ``==`` for a crash box, a sliding contact with
    friction and a plate with AMS. A short deck may end before increment 150. A case is skipped when
    its deck is not on the machine."""
    runs = os.path.expanduser('~/2026_paper_Humberto_graph_NN/runs/fextorch_verif')
    qa = os.path.expanduser('~/repos/ext/openradioss_qa/runs')
    ams = os.path.join(os.path.dirname(HERE), 'verif', 'crash', 'ams', 'runs', 'p_ish24_impact_elastic_f4')
    st, en = {
        'box1_42': (os.path.join(qa, 'CRASH_crashsection_box1_42', 'BOX1BL_0000.rad'),
                    os.path.join(qa, 'CRASH_crashsection_box1_42', 'BOX1BL_0001.rad')),
        'int25_slide': (os.path.join(runs, 'contact', 'int25_slide', 'INT25SLIDE_0000.rad'),
                        os.path.join(runs, 'contact', 'int25_slide', 'INT25SLIDE_0001.rad')),
        'ams_plate': (os.path.join(ams, 'P_ISH24_IMPACT_ELASTIC_F4_0000.rad'),
                      os.path.join(ams, 'P_ISH24_IMPACT_ELASTIC_F4_0001.rad')),
    }[case]
    n1, n2 = 60, 150
    mk = _deck_case(st, en, n1, n2)
    a = mk()
    for _ in range(n2):
        a.step()
    b = mk()
    for _ in range(n1):
        b.step()
    fn = str(tmp_path / 'd.rst')
    save_restart(b, fn)
    c = mk()
    load_restart(c, fn)
    for _ in range(n2 - n1):
        c.step()
    assert c.inc == a.inc > n1          # (a short deck may end before n2)
    _compare(a, c)
