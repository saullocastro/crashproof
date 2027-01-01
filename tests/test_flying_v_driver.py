r"""Driver of the drop test with seats (verif/crash/flying_v/run_drop.py) on a small deck: names of the histories, energy balance, restart"""
import importlib.util
import json
import os

import numpy as np
import pytest

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'verif', 'crash', 'flying_v')


def load(name):
    spec = importlib.util.spec_from_file_location('flying_v_' + name, os.path.join(HERE, name + '.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def deck(n=3, h=10., T=6e-4):
    """Floor of n x n shells with two seats on it falls on a ground plate 1.5 below"""
    k = n + 1
    L = ['*HEADING', '*NODE, NSET=FALL'] + ['%d, %g, %g, 0.' % (1 + i + k * j, h * i, h * j) for j in range(k) for i in range(k)]
    seat = {'A1': (.5 * h, .5 * h), 'B1': (2.5 * h, 2.5 * h)}
    for q, (name, (x, y)) in enumerate(seat.items()):
        L += ['*NODE, NSET=%s_BASE' % name, '%d, %g, %g, 5.' % (101 + 10 * q, x, y), '*NODE, NSET=' + name, '%d, %g, %g, 5.' % (102 + 10 * q, x, y)]
    L += ['*NODE, NSET=GROUND'] + ['%d, %g, %g, -2.5' % (201 + i, x, y) for i, (x, y) in enumerate([(-h, -h), (4 * h, -h), (4 * h, 4 * h), (-h, 4 * h)])]
    L += ['*ELEMENT, TYPE=S4, ELSET=FLOOR'] + ['%d, %d, %d, %d, %d' % (1 + i + n * j, *(a + 1 for a in (i + k * j, i + 1 + k * j, i + 1 + k * (j + 1), i + k * (j + 1)))) for j in range(n) for i in range(n)]
    L += ['*ELEMENT, TYPE=S4, ELSET=GROUND', '50, 201, 202, 203, 204']
    for q, name in enumerate(seat):
        nodes = [1, 2, 1 + k, 2 + k] if q == 0 else [k * k, k * k - 1, k * k - k, k * k - k - 1]
        L += ['*ELEMENT, TYPE=MASS, ELSET=M' + name, '%d, %d' % (60 + q, 102 + 10 * q), '*MASS, ELSET=M' + name, '0.01',
              '*ELEMENT, TYPE=CONN3D2, ELSET=S' + name, '%d, %d, %d' % (70 + q, 101 + 10 * q, 102 + 10 * q), '*CONNECTOR SECTION, ELSET=S%s, BEHAVIOR=B' % name, 'CARTESIAN,',
              '*NSET, NSET=N' + name, ', '.join(map(str, nodes)), '*SURFACE, TYPE=NODE, NAME=N' + name, 'N%s, 1.' % name,
              '*COUPLING, CONSTRAINT NAME=C%s, REF NODE=%d, SURFACE=N%s' % (name, 101 + 10 * q, name), '*DISTRIBUTING']
    L += ['*CONNECTOR BEHAVIOR, NAME=B'] + [r for i in (1, 2, 3) for r in ('*CONNECTOR ELASTICITY, COMPONENT=%d' % i, '50000.')]
    for s in ('FLOOR', 'GROUND'):
        L += ['*SHELL SECTION, ELSET=%s, MATERIAL=ALU' % s, '1., 5']
    L += ['*MATERIAL, NAME=ALU', '*DENSITY', '2.78e-6', '*ELASTIC', '7.3e7, 0.33', '*PLASTIC, HARDENING=JOHNSON COOK', '420000., 683000., 0.73, 0., 0., 0.',
          '*SURFACE INTERACTION, NAME=C', '*FRICTION', '0.5', '*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=HARD', '*INITIAL CONDITIONS, TYPE=VELOCITY']
    L += ['%s, 3, -7925.' % s for s in ('FALL', 'A1', 'A1_BASE', 'B1', 'B1_BASE')]
    L += ['*BOUNDARY', 'GROUND, 1, 6', '*CONTACT', '*CONTACT INCLUSIONS, ALL EXTERIOR', '*CONTACT PROPERTY ASSIGNMENT', ', , C', '*SURFACE, TYPE=ELEMENT, NAME=GROUND_BOTH', 'GROUND, SPOS', 'GROUND, SNEG',
          '*NSET, NSET=KEEL_1', '6,', '*STEP', '*DYNAMIC, EXPLICIT', ', %g' % T, '*BULK VISCOSITY', '0.06, 1.2', '*DLOAD', ', GRAV, 9810., 0., 0., -1.',
          '*OUTPUT, HISTORY, TIME INTERVAL=2e-5', '*CONTACT OUTPUT, SURFACE=GROUND_BOTH', 'CFT']
    for s in ('A1', 'A1_BASE', 'B1', 'KEEL_1'):
        L += ['*NODE OUTPUT, NSET=' + s, 'A3, V3, U3']
    L += ['*OUTPUT, HISTORY, TIME INTERVAL=1e-4', '*ENERGY OUTPUT', 'ALLIE, ALLKE, ETOTAL', '*OUTPUT, HISTORY, TIME INTERVAL=1e-4', '*ENERGY OUTPUT, ELSET=FLOOR', 'ALLIE, ALLKE, ALLPD', '*END STEP', '']
    return '\n'.join(L)


@pytest.mark.filterwarnings('ignore')
def test_histories_and_restart(tmp_path):
    run = load('run_drop').main
    p = tmp_path / 'd.inp'
    p.write_text(deck())

    def curves(out, *until):
        for t in until:
            assert run([str(p), str(tmp_path / out), '--threads', '1', '--status', '50'] + (['--until', str(t)] if t else [])) == 0
        with open(str(tmp_path / out / 'curves.json')) as f:
            return json.load(f)
    a, b = curves('whole', None), curves('parts', 3e-4, None)
    # the names are those of the deck
    assert set(a['nodes']) == {'A1', 'A1_BASE', 'B1', 'KEEL_1'} and set(a['nodes']['A1']) == {'A3', 'V3', 'U3'}
    assert set(a['set_energies']) == {'FLOOR'} and set(a['contact']) == {'GROUND_BOTH'}
    t = np.array(a['nodes']['A1']['V3']['time'])
    assert len(t) == 31 and np.all(t >= 2e-5 * np.arange(31) * (1 - 1e-8)) and len(a['energies']['ALLKE']['time']) == 7
    # the seats start with the speed of the drop; the ground pushes up on the falling part and so down on itself
    assert a['nodes']['A1']['V3']['value'][0] == -7925. and min(a['contact']['GROUND_BOTH']['CFT3']['value']) < 0.
    E = np.array(a['energies']['ETOTAL']['value'])
    assert np.abs(E - E[0]).max() < 0.02 * E[0]
    assert sum(q['value'][-1] for q in (a['energies']['ALLKE'], a['energies']['ALLIE'])) == pytest.approx(E[0], rel=0.1)
    # the same run in two parts: the increment that ends at 3e-4 is shorter there, so the first touch falls at another point of an increment. In this
    # small model such a cut moves the histories by 0.5 to 3.8 % wherever it is made, with friction and without (test_restart_is_exact: the file itself loses nothing)
    for n in a['nodes']:
        x, y = a['nodes'][n]['U3'], b['nodes'][n]['U3']
        assert len(y['time']) == len(x['time']) and np.all(np.diff(y['time']) > 0)
        np.testing.assert_allclose(y['value'], x['value'], atol=0.05 * np.abs(x['value']).max())
    assert b['energies']['ETOTAL']['value'][-1] == pytest.approx(E[-1], rel=1e-3)


def kinematic(**kw):
    """The deck with a rigid coupling for the second seat and a largest increment; no contact"""
    d = deck(**kw)
    i, j = d.index('*CONTACT\n'), d.index('*SURFACE, TYPE=ELEMENT, NAME=GROUND_BOTH')
    d = d[:i] + d[j:]
    d = d.replace('*CONTACT OUTPUT, SURFACE=GROUND_BOTH\nCFT\n', '')
    i = d.rindex('*DISTRIBUTING')
    d = d[:i] + '*KINEMATIC\n1, 6' + d[i + len('*DISTRIBUTING'):]
    T = '%g' % kw.get('T', 6e-4)
    assert '*DYNAMIC, EXPLICIT\n, %s\n' % T in d
    return d.replace('*DYNAMIC, EXPLICIT\n, %s\n' % T, '*DYNAMIC, EXPLICIT\n, %s, , 4e-7\n' % T)


@pytest.mark.filterwarnings('ignore')
@pytest.mark.parametrize('cut', [300, 350])
def test_restart_is_exact(cut, tmp_path):
    r"""A run continued between two increments, in contact with friction, keeps every bit"""
    import torch
    from crashproof.explicit.from_abaqus import model_from_abaqus
    from crashproof.explicit.restart import load_restart, save_restart
    from crashproof.explicit.solver import CrashSolver
    p = tmp_path / 'd.inp'
    p.write_text(deck())

    def solver():
        m = model_from_abaqus(str(p), strict=False)
        return CrashSolver(m[0] if isinstance(m, tuple) else m)
    a, b = solver(), solver()
    for _ in range(cut):
        a.step()
    save_restart(a, str(tmp_path / 'r.pt'))
    load_restart(b, str(tmp_path / 'r.pt'))
    touched = False
    for _ in range(100):
        a.step()
        b.step()
        touched = touched or float(a.fcont.abs().max()) > 0.
    assert not [k for k in ('u', 'v', 'w', 'a', 'fcont') if not torch.equal(getattr(a, k), getattr(b, k))]
    assert touched, 'the increments after the cut must be in contact'


@pytest.mark.filterwarnings('ignore')
@pytest.mark.parametrize('make', ['kinematic', 'general-contact'])
def test_device_time_has_the_curves_of_the_default_mode(make, tmp_path, capsys):
    """Gravity, largest increment, distributing and rigid couplings, or the whole deck with its general contact: nothing stays in torch, and a run in device time in two parts
    has the samples of the default mode"""
    import torch
    run, p, out = load('run_drop').main, tmp_path / 'd.inp', {}
    p.write_text(kinematic() if make == 'kinematic' else deck())
    gpu = torch.cuda.is_available()
    more = dict(default=[[]], device=[['--device-time', '--until', '3e-4'], ['--device-time']])
    if make == 'general-contact':                               # the contact makes the curves depend on where the run is cut: the same parts
        more['default'] = [['--until', '3e-4'], []]
    if gpu:
        more['graph'] = [['--graph']] if make == 'kinematic' else [['--graph', '--until', '3e-4'], ['--graph']]
    for name, parts in more.items():
        for q in parts:
            assert run([str(p), str(tmp_path / name), '--threads', '1', '--status', '70', '--device', 'cuda' if gpu else 'cpu'] + q) == 0
        out[name] = json.loads((tmp_path / name / 'curves.json').read_text())
    assert 'stays in torch' not in capsys.readouterr().out
    a = out.pop('default')
    for b in out.values():
        for n in a['nodes']:
            x, y = a['nodes'][n]['U3'], b['nodes'][n]['U3']
            np.testing.assert_allclose(y['time'], x['time'], rtol=0.02)
            np.testing.assert_allclose(y['value'], x['value'], atol=0.02 * np.abs(x['value']).max())
        assert b['energies']['ETOTAL']['value'][-1] == pytest.approx(a['energies']['ETOTAL']['value'][-1], rel=1e-3)


@pytest.mark.filterwarnings('ignore')
def test_device_time_is_strict(tmp_path):
    """A part without a compiled version stops the run with its name; so do graphs on the CPU"""
    drop, p = load('run_drop'), tmp_path / 'd.inp'
    p.write_text(kinematic())
    (tmp_path / 'g').mkdir()
    with pytest.raises(SystemExit, match='cuda_graph needs'):
        drop.main([str(p), str(tmp_path / 'g'), '--graph'])
    a = drop.arguments([str(p), str(tmp_path / 'g'), '--device-time'])
    from crashproof.explicit import from_abaqus
    from crashproof.explicit.rbe import RBE2
    read = from_abaqus.model_from_abaqus

    def second(*q, **kw):                                       # another rigid element on the same independent node
        m = read(*q, **kw)
        r = next(r for r in m.rigid if isinstance(r, RBE2))
        m.rigid.append(RBE2(r.ind, [3], name='LEG'))
        return m
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(from_abaqus, 'model_from_abaqus', second)
        with pytest.raises(SystemExit, match='LEG stays in torch .its independent node'):
            drop._drop.build(a)
