r"""The comparison of the time per increment with OpenRadioss: page and ``openradioss.json`` with the same numbers, the rules that condense the
measurements, and the Radioss decks of the cases against the Abaqus decks with the same meshes"""
import json
import os
import re
import sys
import warnings

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FOLDER = os.path.join(ROOT, 'verif', 'crash', 'cpu_openradioss')


@pytest.fixture(scope='module')
def tools():
    r"""``page.py`` and ``rad_decks.py`` under names of their own"""
    import importlib.util
    out = []
    for name in ('page', 'rad_decks'):
        spec = importlib.util.spec_from_file_location('cpu_openradioss_' + name, os.path.join(FOLDER, name + '.py'))
        out.append(importlib.util.module_from_spec(spec))
        sys.modules[spec.name] = out[-1]
        spec.loader.exec_module(out[-1])
    return out


def test_page_has_the_numbers_of_the_json(tools):
    r"""``page.py page`` would change nothing, and every number marked in a sentence, ``.. number VALUE = KEY KEY ...``, is that of the JSON file"""
    page = tools[0]
    with open(page.STORE) as f, open(page.PAGE, encoding='utf-8') as g:
        d, text = json.load(f), g.read()
    assert page.page(text, d) == text
    for name, table in page.tables(d).items():
        assert '.. table %s\n\n%s\n\n.. end %s\n' % (name, table, name) in text and table.count('* -') > 10
    marks = re.findall(r'^\.\. number (\S+) = (.+)$', text, re.M)
    assert marks
    body = re.sub(r'^\.\. number .*$', '', text, flags=re.M)
    for shown, keys in marks:
        v = d
        for k in keys.split():
            v = v[k]
        n = len(shown.split('.')[1]) if '.' in shown else 0
        assert '%.*f' % (n, v) == shown, (shown, keys, v)
        assert re.search(r'(?<![\d.])%s(?![\d]|\.\d)' % re.escape(shown), body), shown


def test_condense(tools, tmp_path):
    r"""Median, spread and the differences of energies and displacement on numbers that are known"""
    base = dict(case='hex_pl', threads=8, load=9., n=10, dt=.5)
    rows = [dict(base, code='or-dp', ms=m, parts={}, check=dict(t=1.5, IE=10., KE=2., CE=0., u=[3., 4., 0.])) for m in (1., 1.05, 3.)]
    rows += [dict(base, code='crashproof', ms=2., hist=[[1., 9., 2., 0., 3., 4., 0.], [2., 13., 2., 0., 3., 5., 0.]])]
    path = tmp_path / 'm.jsonl'
    path.write_text('\n'.join(map(json.dumps, rows)) + '\n')
    d = tools[0].condense([str(path)])
    q = d['speed']['hex_pl']['8']['or-dp']
    assert q['ms'] == 1.05 and q['runs'] == 3 and q['spread'] == pytest.approx(2 / 1.05)
    s = d['same']['hex_pl']['or-dp']
    assert s['IE'] == pytest.approx(.1) and s['KE'] == pytest.approx(0.) and s['u'] == pytest.approx(.5 / 5)
    assert '[#s]_' in tools[0].shown(q)


@pytest.mark.parametrize('case, twin', [('tet10_pl', 'tet10_pl'), ('ties', 'ties')])
def test_decks_are_those_of_abaqus(tools, tmp_path, case, twin):
    r"""Nodes, elements, start velocities and mass of the Radioss deck, read by crashproof, are those of the Abaqus deck"""
    from crashproof.explicit.from_abaqus import model_from_abaqus
    from crashproof.explicit.from_radioss import model_from_radioss
    rad = tools[1]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        a = model_from_abaqus(rad.abq.write(str(tmp_path), twin, .01))
        r = model_from_radioss(rad.write(str(tmp_path), case, .01), strict=False)
    assert r.radioss.unsupported == ['/INIVEL/NODE: keyword not supported']
    V, watch = rad.velocities(case)
    X = np.asarray(r.X0)
    own = np.asarray(a.X0)[len(X):]                     # C3D10M has an internal node in every element, after the nodes of the deck
    assert len(own) == (sum(len(b.conn) for b in a.blocks) if case == 'tet10_pl' else 0)
    np.testing.assert_allclose(X, np.asarray(a.X0)[:len(X)], atol=1e-9)
    np.testing.assert_allclose(V, np.asarray(a.v0)[:len(X)], atol=1e-7)
    assert 0 <= watch < len(X)
    conn = lambda m: np.vstack([np.asarray(b.conn)[:, :10] for b in m.blocks])
    np.testing.assert_array_equal(conn(r), conn(a))
    assert r.T == pytest.approx(.01) and r.dt_factor == .9
