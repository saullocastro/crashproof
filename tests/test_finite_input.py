r"""Input that is not finite is refused in the set-up, with the array and the first index (:mod:`crashproof.explicit.finite`)"""
import copy
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from test_batch_models import strip  # noqa: E402
from crashproof.explicit.batch_models import BatchSolver  # noqa: E402
from crashproof.explicit.contact import Surface, Type7  # noqa: E402
from crashproof.explicit.damping import RayleighDamping  # noqa: E402
from crashproof.explicit.ductile import DamageEvolution, JohnsonCookInitiation, ShearInitiation  # noqa: E402
from crashproof.explicit.finite import check_input  # noqa: E402
from crashproof.explicit.from_abaqus import model_from_abaqus  # noqa: E402
from crashproof.explicit.fused_contact import FusedType25  # noqa: E402
from crashproof.explicit.model import Amplitude, Load, Prescribed  # noqa: E402
from crashproof.explicit.pretension import ElementCut, PretensionSection  # noqa: E402
from crashproof.explicit.rwall import RigidWallPlane  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402

NAN, INF = math.nan, math.inf


def _set(a, i, x):
    a = np.array(a, float)
    a[i] = x
    return a


def _change(what, x):
    m = strip()
    nn = m.nn
    if what == 'X0':
        m.X0 = _set(m.X0, (5, 1), x)
    elif what in ('v0', 'w0'):
        setattr(m, what, _set(np.zeros((nn, 3)), (7, 2), x))
    elif what == 'added_mass':
        m.added_mass = _set(np.zeros(nn), 4, x)
    elif what == 'T':
        m.T = x
    elif what == 'load':
        m.loads[0].value = _set(np.ones(3), 1, x)
    elif what == 'load, one number':
        m.loads[0].value = x
    elif what == 'amplitude':
        m.loads[0].amplitude = Amplitude('table', t=[0., 1e-4, 1.], f=[0., x, 1.])
    elif what == 'amplitude times':
        m.loads[0].amplitude = Amplitude('table', t=np.array([0., 1e-4, x]), f=np.ones(3))
    elif what == 'motion':
        m.prescribed.append(Prescribed([26, 25], [0, 1], 'velocity', _set(np.ones((2, 2)), (1, 0), x)))
    elif what == 'thickness':
        m.blocks[0].t0 = _set(m.blocks[0].t0, 3, x)
    elif what == 'modulus':
        m.blocks[0].material.E = x
    elif what == 'hardening':
        m.blocks[0].material.h.a = x
    elif what == 'damage':                                     # a law in a dictionary of the block
        m.blocks[0].laws = {'a': [(JohnsonCookInitiation(0.1, x), DamageEvolution('displacement', 0.1))]}
    elif what == 'limit in a function':
        m.blocks[0].material.damage = ShearInitiation([(0.1, 1., 0.), (x, 2., 0.)])
    elif what == 'friction':
        m.contacts.append(Type7(np.arange(3), Surface(m.blocks[0].conn[4:]), fric=x, gap_min=1.))
    elif what == 'damping':
        m.walls.append(RayleighDamping(alpha=x))
    return m


CASES = {'X0': r'model\.X0 is %s at index \[5, 1\] \(node 5, component 1\)', 'v0': r'model\.v0 is %s at index \[7, 2\]',
         'w0': r'model\.w0 is %s at index \[7, 2\]', 'added_mass': r'model\.added_mass is %s at index 4', 'T': r'model\.T is %s:',
         'load': r'model\.loads\[0\]\.value is %s at index 1', 'load, one number': r'model\.loads\[0\]\.value is %s:',
         'amplitude': r'model\.loads\[0\]\.amplitude\.f is %s at index 1', 'amplitude times': r'model\.loads\[0\]\.amplitude\.t is %s at index 2',
         'motion': r'model\.prescribed\[1\]\.value is %s at index \[1, 0\]', 'thickness': r'model\.blocks\[0\]\.t0 is %s at index 3',
         'modulus': r'model\.blocks\[0\]\.material\.E is %s', 'hardening': r'model\.blocks\[0\]\.material\.h\.a is %s',
         'damage': r"model\.blocks\[0\]\.laws\['a'\]\[0\]\[0\].* is %s", 'limit in a function': r'model\.blocks\[0\]\.material\.damage.* is %s',
         'friction': r'model\.contacts\[0\]\.fric is %s', 'damping': r'model\.walls\[0\]\.alpha is %s'}


@pytest.mark.parametrize('x', [NAN, INF, -INF])
@pytest.mark.parametrize('what', CASES)
def test_refused(what, x):
    r"""nan and infinity, one number or in an array: an error in the set-up with the name and the first index"""
    try:
        m = _change(what, x)
    except ValueError:                                         # refused by the constructor of the part itself
        return
    with pytest.raises(ValueError, match=CASES[what] % x):
        CrashSolver(m)


def test_first_index_and_design():
    r"""The first of several numbers is named; a batch names the design"""
    m = strip()
    m.X0 = _set(_set(m.X0, (9, 0), NAN), (4, 2), INF)
    with pytest.raises(ValueError, match=r'model\.X0 is inf at index \[4, 2\]'):
        check_input(m)
    with pytest.raises(ValueError, match=r'design b: model\.X0 is inf at index \[4, 2\]'):
        BatchSolver([strip(), m], names=['a', 'b'])


def test_infinite_on_purpose():
    r"""Constants without a limit stay: no failure strain, no melting, a damping without end, no largest gap; a model may be used again"""
    m = strip()
    h = m.blocks[0].material.h
    h.eps_max = h.sig_max = h.t_melt = INF
    m.walls.append(RayleighDamping(alpha=1.))
    m.contacts.append(Type7(np.arange(3), Surface(m.blocks[0].conn[4:]), gap_min=1.))
    assert m.walls[0].tstop == INF and m.contacts[0].gap_max == INF
    for _ in range(2):
        CrashSolver(m).step()


def test_results_are_no_input():
    r"""A compiled contact in the model as made by the user, and the results that a failed run left on
    the contacts, walls and ties are no input; the constants of the same objects are"""
    m = strip()
    c = FusedType25(Surface(m.blocks[0].conn[4:]))
    p = PretensionSection(ElementCut(m.blocks[0], [0]), force=1.)
    w = RigidWallPlane((0., 0., -9.), (0., 0., 1.))
    m.contacts.append(c)
    m.walls += [p, w]
    assert c.dt_contact == INF and p.t_lock == INF
    check_input(m)
    c.energy = c.efric = w.work = p.work = p.t_locked = NAN
    c.fn_sum = np.full(3, NAN)
    check_input(m)
    c.fric = NAN
    with pytest.raises(ValueError, match=r'model\.contacts\[0\]\.fric is nan'):
        check_input(m)


DECK = '''*NODE
1, 0., 0., 0.
2, 1., 0., 0.
3, 1., 1., 0.
4, 0., 1., 0.
*ELEMENT, TYPE=S4R, ELSET=inf
1, 1, 2, 3, 4
*NSET, NSET=nan
3, 4
*SHELL SECTION, ELSET=inf, MATERIAL=M
0.1, 5
*MATERIAL, NAME=M
*DENSITY
2.7e-9
*ELASTIC
70000., 0.3
*AMPLITUDE, NAME=A
0., 0., 1., 1.
*STEP
*DYNAMIC, EXPLICIT
, 1e-5
*CLOAD, AMPLITUDE=A
nan, 3, 5.
*INITIAL CONDITIONS, TYPE=VELOCITY
nan, 3, 1.
*END STEP
'''.replace('''*INITIAL CONDITIONS, TYPE=VELOCITY
nan, 3, 1.
''', '')


@pytest.mark.parametrize('old, new, where', [
    ('nan, 3, 5.', 'nan, 3, nan', r'CLOAD.*data line 1, item 3'), ('0., 0., 1., 1.', '0., 0., 1., inf', r'AMPLITUDE.*data line 1, item 4'),
    ('3, 1., 1., 0.', '3, 1., 1e999, 0.', r'NODE.*data line 3, item 3'), ('0.1, 5', 'NaN, 5', r'SHELL SECTION.*data line 1, item 1'),
    ('70000., 0.3', 'Infinity, 0.3', r'ELASTIC.*data line 1, item 1'), ('2.7e-9', 'nan', r'DENSITY.*data line 1, item 1')])
def test_abaqus_reader(old, new, where, tmp_path):
    r"""A number in an Abaqus deck: the keyword, its line and the place on the data line; sets may be called nan and inf"""
    f = tmp_path / 'job.inp'
    f.write_text(DECK)
    CrashSolver(model_from_abaqus(str(f)))
    assert DECK.count(old) == 1
    f.write_text(DECK.replace(old, new))
    with pytest.raises(ValueError, match=r'(?s)not finite.*' + where):
        CrashSolver(model_from_abaqus(str(f)))
