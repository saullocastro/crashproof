r"""The comparison of the fuselage drop test: rules of ``drop_5fr.py`` on curves with known answers, page and ``drop_5fr.json`` with the same numbers,
and the parts of the small crush model of ``small_crush.py``"""
import json
import os
import re
import sys
import types

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'verif', 'crash', 'fuselage_drop'))
import drop_5fr  # noqa: E402
import small_crush  # noqa: E402


@pytest.fixture(scope='module')
def stored():
    with open(drop_5fr.STORE) as f:
        return json.load(f)


@pytest.fixture(scope='module')
def text():
    with open(drop_5fr.PAGE, encoding='utf-8') as f:
        return f.read()


def test_tables_of_the_page_are_those_of_the_json(stored, text):
    r"""``drop_5fr.py page`` would not change the page"""
    assert drop_5fr.page(text, stored) == text


def test_numbers_in_the_sentences_of_the_page(stored, text):
    r"""Every number listed in the comments of the page, ``.. number VALUE = TABLE RUN KEY``, is that of the JSON"""
    marks = re.findall(r'^\.\. number (\S+) = (\w+) (\w+) (\w+)$', text, re.M)
    assert len(marks) >= 8
    body = re.sub(r'^\.\. number .*$', '', text, flags=re.M)
    for shown, table, run, key in marks:
        n = len(shown.split('.')[1]) if '.' in shown else 0
        assert '%.*f' % (n, stored[table][run][key]) == shown, (shown, table, run, key)
        assert re.search(r'(?<![\d.])%s(?![\d]|\.\d)' % re.escape(shown), body), shown


def curves(v, contact, end=0.3):
    r"""A run in which all parts move with the velocity ``v(t)`` (mm/s)"""
    t = np.arange(0, end + 1e-9, 1e-3)
    u = np.append(0., np.cumsum((v(t)[1:] + v(t)[:-1]) / 2 * 1e-3))
    m = {s: dict(V=list(v(t)), U=list(u)) for s in ('all', 'left', 'right')}
    m['all']['V'][95] = None                                                       # a time that the file does not have
    e = lambda x: dict(time=list(t), value=list(1e6 * x))
    k = 0.5e-6 * sum(drop_5fr.MASS.values()) * v(t) ** 2
    return dict(time=list(t), motion={'PART-1-1.%s-1' % drop_5fr.NAMES.get(p, (p,))[0].upper(): m for p in drop_5fr.MASS},
                force=dict(contact=dict(time=list(t), value=list(contact(t)))), energies=dict(ALLKE=e(k), ALLIE=e(k[0] - k), ALLPD=e(0.5 * (k[0] - k)), ALLWK=e(0. * t),
                                                                                         ALLPW=e(0. * t), ETOTAL=e(k[0] + 10. * t)))


def test_rules_on_a_constant_deceleration():
    r"""From -9 m/s to +3 m/s with 40 m/s^2: way, acceleration, force and energies in closed form"""
    a, total = 4e4, sum(drop_5fr.MASS.values())
    q, c = drop_5fr.numbers(curves(lambda t: -9e3 + a * t, lambda t: 0. * t + total * (a + 9810.)))
    assert q['fall'] == pytest.approx(9e3 ** 2 / (2 * a), rel=1e-3) and q['crush'] == pytest.approx(q['fall'] - 35.)
    assert q['crush_time'] == pytest.approx(225.) and q['rebound'] == pytest.approx(3.)
    assert q['rise'] == pytest.approx(3e3 ** 2 / (2 * a), rel=1e-2)
    assert q['acc'] == pytest.approx(a / 9810., rel=1e-6)
    assert q['force'] == pytest.approx(total * (a + 9810.) / 1e6) and q['force_balance'] == pytest.approx(q['force'], rel=1e-6)
    assert q['kinetic'] == pytest.approx(q['kinetic_mass']) and q['created'] == pytest.approx(3.)
    assert q['rest'] == pytest.approx(q['plastic'])


def test_verdicts():
    r"""One case of each verdict, with and without the twin of crashproof, and a missing value"""
    v = drop_5fr.verdict
    assert v(10.5, 10., 11., [8.]) == 'scatter' and v(8.5, 10., 11., [8.]) == 'open' and v(7., 10., 11., [8.]) == 'above'
    assert v(7., 10., 11., [8.], twin=-3.) == 'scatter' and v(None, 10., 11., []) is None


def test_another_run_gets_its_columns(stored):
    r"""A later run of crashproof needs its name only"""
    q = json.loads(json.dumps(stored))
    q['runs'].append('edges')
    q['values']['edges'], q['common']['edges'] = q['values']['gpu'], q['common']['gpu']
    L = drop_5fr.tables(q)['whole']
    assert sum('crashproof (edges)' in x for x in L) == 1 and len(L) > len(drop_5fr.tables(stored)['whole'])


def test_bulk_viscosity_of_the_small_model():
    r"""Power of a uniform stretch and of a uniform curvature rate in closed form, none in a rigid rotation, also for a tilted element"""
    f64 = dict(dtype=torch.float64)
    x = torch.tensor([[0, 0, 0], [10, 1, 0], [11, 9, 0], [-1, 8, 0]], **f64)
    c, s = np.cos(0.7), np.sin(0.7)
    Q = torch.tensor([[1, 0, 0], [0, c, -s], [0, s, c]], **f64) @ torch.tensor([[c, 0, s], [0, 1, 0], [-s, 0, c]], **f64)
    b = types.SimpleNamespace(conn=np.array([[0, 1, 2, 3]]), thk=torch.tensor([0.5], **f64), material=types.SimpleNamespace(E=73e6, rho=2.78e-6, nu=0.33))
    A = 0.5 * float(torch.linalg.cross(x[2] - x[0], x[3] - x[1]).norm())
    rc = (73e6 * 2.78e-6 / (1 - 0.33 ** 2)) ** 0.5

    def work(v, w):
        z = torch.zeros(4, 3, **f64)
        q = types.SimpleNamespace(X0=x @ Q.T, u=z, v=v @ Q.T, w=w @ Q.T, fint=z.clone(), mint=z.clone(), nn=4, dev='cpu', dtype=torch.float64)
        k = small_crush.BulkViscosity(b, 0.06, 0.05)
        k.setup(q)
        k.forces(q, 1.)
        assert float(k.eint) == pytest.approx(float((q.fint * q.v + q.mint * q.w).sum()), abs=1e-9)
        return float(k.eint)
    z = torch.zeros(4, 3, **f64)
    assert work(3. * x * torch.tensor([1., 0., 0.], **f64), z) == pytest.approx(0.06 * rc * A ** 1.5 * 0.5 * 9., rel=1e-12)
    assert work(z, torch.stack((-2. * x[:, 1], 5. * x[:, 0], z[:, 0]), 1)) == pytest.approx(0.05 * rc * A ** 1.5 * 0.5 ** 3 / 12. * 49., rel=1e-12)
    o = torch.tensor([1., 2., 3.], **f64).expand(4, 3)
    assert work(torch.linalg.cross(o, x), o) < 1e-20


def test_small_model_runs_and_keeps_its_energy():
    r"""The first 0.3 ms with all options: all ties hold their nodes, the balance is kept; the only damping of the shells is the bulk viscosity"""
    q = small_crush.run(until=3e-4, options=('viscosity=0.06', 'drilling=1'))
    e = {k: np.array(v) for k, v in q['energies'].items()}
    balance = e['ALLKE'] + e['ALLIE'] + e['ALLCT'] - e['ALLWK']
    assert np.abs(balance / balance[0] - 1.).max() < 1e-3 and e['ALLVD'][-1] > 0. and e['damping'][-1] == 0.
    assert {round(sum(k[0].values()), 9) > 0. for k in q['kinetic'].values()} == {True}
