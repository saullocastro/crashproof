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


def sentences(text):
    r"""The page without tables, code, comments, roles, literals and file names"""
    text = re.sub(r'\.\. table (\w+)\n.*?\.\. end \1\n', '', text, flags=re.S)
    text = text[:text.index('.. The numbers of the sentences')]
    text = re.sub(r'\.\. code-block:: bash\n\n(?:    .*\n)+', '', text)
    text = re.sub(r'^(?:\.\. .*|    :width: .*)$', '', text, flags=re.M)
    return re.sub(r'``.*?``|:\w+:`.*?`|doi \S+|CC-BY-4.0|5FR_JOB1|F-28|S4\b|CFC 60|commit \w+|\(c33d94d', '', text)


def test_numbers_in_the_sentences_of_the_page(stored, text):
    r"""Every number listed at the end of the page, ``.. number VALUE = TABLE RUN KEY``, is that of the JSON files, and the sentences have no other number"""
    marks = re.findall(r'^\.\. number (\S+) = (\w+) (\w+) (\w+)$', text, re.M)
    assert len(marks) == len(re.findall(r'^\.\. number', text, re.M)) >= 50
    body = sentences(text)
    found = set(re.findall(r'(?<![\w.])\d[\d,]*(?:\.\d+)?(?:e-?\d+)?', body))
    found = {x.rstrip(',') for x in found}
    data = dict(stored, small=drop_5fr.small()[1], strut=drop_5fr.struts()[1])
    for shown, table, run, key in marks:
        n = len(shown.split('.')[1]) if '.' in shown else 0
        x = data[table][run][key]
        assert '%.*f' % (n, abs(x) if table == 'summary' else x) == shown, (shown, table, run, key)
        assert shown in found, shown
    constants = set(re.search(r'^\.\. constant (.*)$', text, re.M).group(1).split())
    assert found - {m[0] for m in marks} - constants == set() and constants <= found


def test_words_within_and_above_the_scatter(stored, text):
    r"""What the sentences call within or above the scatter is so; no line of the first two tables above it is missing"""
    lists = {w: re.search(r'^\.\. %s (.*)$' % w, text, re.M).group(1).split() for w in ('within', 'above')}
    ratio = stored['summary']['ratio']
    assert all(ratio[k] <= 1 for k in lists['within']) and all(ratio[k] > 1 for k in lists['above'])
    lines = set(drop_5fr.ROWS) | {'plastic_' + p for p in drop_5fr.PARTS}
    assert lines - set(lists['within']) - set(lists['above']) == {'crush', 'crush_left'}            # 1.2 and 1.6, named with their number


def test_summary_is_that_of_the_values(stored):
    r"""Means, difference, scatter and ratio again from the four runs"""
    v, s = stored['values'], stored['summary']
    for k in list(drop_5fr.ROWS) + ['plastic_' + p for p in drop_5fr.PARTS]:
        g, c, d, o = (v[n][k] for n in ('gpu', 'cpu', 'double', 'single'))
        tol = 1e-4 * max(map(abs, (g, c, d, o)))
        assert s['difference'][k] == pytest.approx((g + c - d - o) / 2, abs=tol)
        assert s['scatter'][k] == pytest.approx(max(abs(g - c), abs(d - o)), abs=tol)
        assert s['ratio'][k] == pytest.approx(abs(s['difference'][k]) / s['scatter'][k], rel=1e-3)
    c, a = stored['curves'], s['force_apart']                                                        # largest difference of the force, from the curves of the figure
    f = {n: np.array(c[n]['force']) for n in ('gpu', 'cpu', 'double', 'single')}
    x = (f['gpu'] + f['cpu'] - f['double'] - f['single']) / 2
    assert abs(x).max() == pytest.approx(abs(a['difference']), abs=0.01) and c['gpu']['time'][abs(x).argmax()] == pytest.approx(a['ms'])
    for n in ('gpu', 'cpu', 'double', 'single', 'no_viscosity'):                                    # the budget of the page is closed
        x = v[n]
        assert x['start'] + x['gravity'] + x['created'] == pytest.approx(x['plastic'] + x['rest'] + x['viscous'] + x['kinetic'], abs=3)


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


def test_first_plateau_and_minimum_of_the_force():
    r"""The fall between the two humps is found, not the larger one before half of the peak nor the one after the peak; the largest difference of two pairs by hand"""
    t = np.arange(121.)
    f = np.interp(t, [0, 10, 20, 40, 50, 60, 80, 100, 120], [0, 90, 10, 140, 130, 150, 100, 200, 0])
    assert drop_5fr.first_drop(f) == (60, 80)
    low = f - 30. * np.exp(-((t - 70.) / 3.) ** 2)
    c = {n: dict(time=t, force=x) for n, x in dict(a=low + 1., b=low - 1., c=f, d=f + 4. * (t == 5.)).items()}
    q = drop_5fr.force_apart(c, 'ab', 'cd')
    assert q['difference'] == pytest.approx(-30.) and q['ms'] == 70. and q['percent'] == pytest.approx(-100 * 30. / 125.)
    assert (q['crashproof_then'], q['abaqus_then'], q['abaqus'], q['abaqus_ms']) == pytest.approx((2., 0., 4., 5.))


def test_comparison_of_two_pairs():
    r"""Difference of the means, scatter and ratio by hand, equal runs, and the chance of a ratio above 1 for four draws of one distribution"""
    q = drop_5fr.compare((9., 11.), (12., 13.))
    assert q == dict(difference=-2.5, percent=-20., scatter=2., ratio=1.25)
    assert drop_5fr.compare((1., 1.), (1., 1.))['ratio'] is None
    # with x = mean difference, y, z = differences of the pairs over the square root of 2, three independent normal numbers: |x| > sqrt(2) max(|y|, |z|)
    from scipy import integrate, stats
    p = integrate.quad(lambda x: 2 * stats.norm.pdf(x) * (2 * stats.norm.cdf(x / 2 ** 0.5) - 1) ** 2, 0, 12)[0]
    assert drop_5fr.chance() == pytest.approx(100 * p, abs=0.2)


def test_another_run_gets_its_column(stored):
    r"""A later run of crashproof needs its name only"""
    q = json.loads(json.dumps(stored))
    q['runs'].append('edges')
    q['values']['edges'] = q['values']['gpu']
    L = drop_5fr.tables(q)['whole']
    assert sum('crashproof, EDGES' in x for x in L) == 1 and len(L) == len(drop_5fr.tables(stored)['whole']) + len(drop_5fr.ROWS) + 1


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


def test_cut_of_a_strut_and_a_bay(tmp_path):
    r"""``strut.py`` on a deck of our own: parts, prescribed nodes, ties; the reader takes the deck of the bay, and its ties add the mass of the rule only with the option"""
    import run_drop
    import strut
    P, E, sets = {}, {}, {}
    y, z = strut.FOOT

    def plate(name, x, h, size=10.):                                                # 4 x 4 squares in a plane x
        k = 1000 * (len(sets) + 1)
        for j in range(5):
            for i in range(5):
                P[k + 5 * j + i] = [x, y + size * i, z + size * j]
        sets[name] = [k + 4 * j + i for j in range(4) for i in range(4)]
        E.update({k + 4 * j + i: [k + 5 * j + i, k + 5 * j + i + 1, k + 5 * j + i + 6, k + 5 * j + i + 5] for j in range(4) for i in range(4)})
        thick[name] = h
    thick = {}
    for name, x, h in (('clips', 1000., 0.5), ('frames', 1001.5, 1.8), ('skin', 1030., 1.5)):
        plate(name, x, h, 9. if name == 'frames' else 10.)               # equal meshes would have no negative weights, so no added mass
    P.update({9000 + k: [900. + 200. * (k in (1, 2)), 1000. + 300. * (k > 1), -1690.] for k in range(4)})
    E[9000], sets['ground'], thick['ground'] = [9000, 9001, 9002, 9003], [9000], 50.
    tie = [('TIE3', '*TIE, NAME=TIE3, POSITION TOLERANCE=1., ADJUST=NO, TYPE=SURFACE TO SURFACE, NO ROTATION', 'S', 'M')]
    q = dict(nodes=P, elements=E, sets={**{p: [] for p in strut.PARTS}, **sets}, thick=thick, ties=tie, surfaces=dict(S=[('frames', 'SNEG')], M=[('clips', 'SPOS')]))
    o = dict(strut.DEFAULT, model='bay', until='1e-5')
    keep, held = strut.bay(q, o)
    assert {p: len(e) for p, e in keep.items() if e} == dict(clips=16, frames=16, skin=16, ground=1) and not any(held.values())
    path = str(tmp_path / 'bay.inp')
    with open(path, 'w') as f:
        f.write('\n'.join(strut.deck(q, o)) + '\n')
    back = strut.read(path)
    assert back['ties'][0][0] == 'TIE3' and set(back['elements']) == set(E)
    mass = [float(run_drop.build(run_drop.arguments([path, str(tmp_path), '--shell', 'shell4fi', '--torch', '--tie-mass', k])).mass.sum()) for k in '01']
    frame = 2.78e-6 * 1.8 * 36. ** 2
    assert 0.01 * frame < mass[1] - mass[0] < frame
    assert 'NODE TO SURFACE' in ''.join(strut.deck(q, dict(o, ties='TIE3'))) and '*TIE' not in ''.join(strut.deck(q, dict(o, only='TIE1')))


def test_small_model_runs_and_keeps_its_energy():
    r"""The first 0.3 ms with all options: all ties hold their nodes, the balance is kept; the only damping of the shells is the bulk viscosity"""
    q = small_crush.run(until=3e-4, options=('viscosity=0.06', 'drilling=1'))
    e = {k: np.array(v) for k, v in q['energies'].items()}
    balance = e['ALLKE'] + e['ALLIE'] + e['ALLCT'] - e['ALLWK']
    assert np.abs(balance / balance[0] - 1.).max() < 1e-3 and e['ALLVD'][-1] > 0. and e['damping'][-1] == 0.
    assert {round(sum(k[0].values()), 9) > 0. for k in q['kinetic'].values()} == {True}
