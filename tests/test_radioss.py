"""Tests of the OpenRadioss deck reader (crashproof.radioss)

The small decks are in tests/data/radioss: ``tube_reduced_0000.rad`` is a crash-tube
model reduced to 40 shells per part (all keyword blocks of the original kept),
``features_0000.rad`` exercises the other keywords. Two optional tests read larger
inputs given by environment variables:

- ``CRASHPROOF_RADIOSS_TUBE``: the full crash-tube starter deck (34,999 nodes);
- ``CRASHPROOF_OPENRADIOSS_QA``: a directory with OpenRadioss QA decks (*_0000.rad).
"""
import glob
import os
import warnings

import numpy as np
import pytest

from crashproof.radioss import (RadiossReadError, RadiossWarning, _float, _int,
                              _layout, _card, read_engine, read_starter)

DATA = os.path.join(os.path.dirname(__file__), 'data', 'radioss')
TUBE = os.path.join(DATA, 'tube_reduced_0000.rad')
FEAT = os.path.join(DATA, 'features_0000.rad')


def _read(path):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RadiossWarning)
        return read_starter(path)


@pytest.fixture(scope='module')
def tube():
    return _read(TUBE)


@pytest.fixture(scope='module')
def feat():
    return _read(FEAT)


# ---------------------------------------------------------------- fields

def test_float_forms():
    r"""Fortran forms of numbers (``D`` exponent, exponent without letter, blank
    field) are read exactly."""
    assert _float('') == 0.0
    assert _float('  1.5E-3 ') == 1.5e-3
    assert _float('2.5D+2') == 250.0
    assert _float('1.5-3') == 1.5e-3
    assert _float('.5') == 0.5
    assert _int('   ') == 0
    assert _int(' 12') == 12
    assert _int('3.') == 3
    with pytest.raises(ValueError):
        _int('3.5')


def test_layout_and_free_format():
    r"""A card is read by its fixed columns or by commas, with the same values;
    a missing card gives zeros."""
    lay = _layout('%10d          %20lg%5s', 'a b c')
    assert [(n, s, e, k) for n, s, e, k in lay] == [
        ('a', 0, 10, 'i'), ('b', 20, 40, 'f'), ('c', 40, 45, 's')]
    assert _card('         7' + ' ' * 10 + '%20s' % '2.5' + '  abc', lay) == {
        'a': 7, 'b': 2.5, 'c': 'abc'}
    assert _card('7, 2.5, abc', lay) == {'a': 7, 'b': 2.5, 'c': 'abc'}
    assert _card(None, lay) == {'a': 0, 'b': 0.0, 'c': ''}


# ---------------------------------------------------------------- crash tube

def test_tube_header(tube):
    r"""Run name, title, version and units of the reduced tube deck; the blank
    input-unit card stays blank."""
    assert tube.runname == 'TUBE_CRASH'
    assert tube.title == 'CRASH TUBE OBLIQUE'
    assert tube.version == 140
    # the input-unit card is blank in this deck; the work units are on the next card
    assert tube.units == {'input': ('', '', ''), 'work': ('g', 'mm', 'ms')}


def test_tube_mesh(tube):
    r"""The reduced tube deck has 120 shells in 3 parts, and all their nodes are in the node table."""
    assert tube.shell['nodes'].shape == (120, 4)
    assert np.array_equal(np.unique(tube.shell['part']), [1, 2, 3])
    # every shell node and rigid-body master is a node of the deck
    idx = tube.node_index(tube.shell['nodes'])
    assert np.array_equal(tube.node_id[idx], tube.shell['nodes'])
    assert tube.xyz.shape == (len(tube.node_id), 3)
    assert not tube.sh3n and not tube.brick


def test_tube_material_property_part(tube):
    r"""Johnson-Cook material, shell properties and parts of the tube deck have
    the values of the cards."""
    assert len(tube.parts) == 3 and len(tube.props) == 3
    m = tube.mats[1]
    assert m['law'] == 'PLAS_JOHNS' and m['Iflag'] == 0
    assert (m['a'], m['b'], m['n']) == (337.0, 343.0, 0.41)
    assert (m['rho_I'], m['E'], m['nu']) == (0.0027, 70000.0, 0.3)
    p = tube.props[1]
    assert (p['type'], p['Ishell'], p['Ish3n'], p['Idrill'], p['N']) == (
        'SHELL', 24, 30, 1, 5)
    assert p['Thick'] == pytest.approx(1.14592)
    assert (p['Ithick'], p['Iplas']) == (1, 0)
    assert tube.props[3]['Thick'] == 1.0
    assert tube.parts[3] == {'title': 'Impactor_Plate', 'prop_ID': 3, 'mat_ID': 1,
                             'subset_ID': 3, 'Thick': 0.0, 'Irigid': 0}


def test_tube_rigid_bodies_bcs_velocity(tube):
    r"""Rigid bodies, boundary conditions and initial velocity of the tube deck have the card values.
    """
    assert sorted(tube.rbodies) == [1, 2, 3]
    rb = tube.rbodies[2]
    assert (rb['node_ID'], rb['grnd_ID'], rb['Mass']) == (30627, 3, 64771.87)
    assert tube.bcs[2]['dofs'].tolist() == [True, True, False, True, True, True]
    assert tube.bcs[3]['dofs'].tolist() == [False, True, False, True, False, True]
    assert tube.bcs[1]['grnd_ID'] == 5
    v = tube.inivel[1]
    assert (v['type'], v['Vz'], v['grnd_ID']) == ('TRA', -12.0, 4)


def test_tube_contact_controls_output(tube):
    r"""TYPE25 contact, surfaces, node groups, controls and ``/TH`` requests of
    the tube deck match its cards."""
    c = tube.interfaces[1]
    assert c['type'] == 'TYPE25'
    assert (c['surf_ID1'], c['Istf'], c['Igap'], c['Idel'], c['Iedge']) == (
        1, 4, 1, 2, 1)
    assert (c['Fric'], c['Stmin'], c['Inacti']) == (0.25, 1000.0, 5)
    assert tube.surfaces[1]['ids'].tolist() == [1, 2, 3]
    assert tube.groups['GRNOD'][5]['ids'].tolist() == [30626]
    assert tube.controls['AMS'] == {'grpart_ID': 0}
    assert tube.controls['DEF_SHELL']['Ioffset'] == 1
    assert [t['keyword'] for t in tube.th] == [
        '/TH/NODE', '/TH/INTER', '/TH/PART', '/TH/RBODY', '/TH/NODE']
    assert tube.th[0]['variables'] == ['DX', 'DY', 'DZ', 'VX', 'VY', 'VZ']


def test_unknown_keywords_warned_and_kept():
    r"""Keywords the reader does not know give a ``RadiossWarning``, and their
    lines are kept unchanged."""
    with pytest.warns(RadiossWarning) as rec:
        d = read_starter(TUBE)
    msgs = ' '.join(str(w.message) for w in rec)
    for kw in ('/IOFLAG', '/RANDOM', '/SHFRA/V4', '/SPMD'):
        assert kw in msgs
    kept = {u['keyword']: u['lines'] for u in d.unknown}
    assert kept['/RANDOM'] == ['               0.001                   0']


def test_engine_deck():
    r"""Run, time-history and version entries of the engine deck of the tube;
    other keywords are listed."""
    e = read_engine(os.path.join(DATA, 'tube_reduced_0001.rad'))
    assert e['run'] == {'name': 'tube_crash', 'number': 1, 'Tstop': 2.0}
    assert e['tfile'] == {'number': 4, 'dt': 0.01}
    assert e['version'] == 2026
    assert [o['keyword'] for o in e['other']] == ['/PRINT/-100', '/MON/ON']


def test_engine_keywords(tmp_path):
    r"""``/ANIM``, ``/DT`` and ``/STOP`` of a small engine deck give the values
    written on their cards."""
    p = tmp_path / 'x_0001.rad'
    p.write_text('#comment\n/RUN/x/1\n 10.\n/ANIM/DT\n0. 0.5\n/ANIM/ELEM/EPSP\n'
                 '/DT/NODA/CST/0\n0.9 1e-4\n/DT/AMS/0\n0.9 1e-4\n'
                 '/STOP\n0 0 0 1 1 1\n')
    e = read_engine(p)
    assert e['anim'] == {'Tstart': 0.0, 'Tfreq': 0.5}
    assert e['anim_vars'] == ['/ANIM/ELEM/EPSP']
    assert e['dt'][0]['keyword'] == '/DT/NODA/CST/0'
    assert (e['dt'][0]['Tscale'], e['dt'][0]['Tmin']) == (0.9, 1e-4)
    assert e['dt'][1]['values'] == [0.9, 1e-4]
    assert e['stop'] == {'Emax': 0.0, 'Mmax': 0.0, 'Nmax': 0.0, 'NTH': 1,
                         'NANIM': 1, 'NERR': 1}


# ---------------------------------------------------------------- feature deck

def test_features_mesh(feat):
    r"""Nodes, shells, triangles and bricks of the feature deck have the values of its cards.

    They include a ``D`` exponent, a free-format line, and the angle and thickness of single
    elements."""
    assert feat.units['input'] == ('kg', 'm', 's')
    assert feat.version == 2026
    assert len(feat.node_id) == 12
    assert feat.xyz[10].tolist() == [3.0, 0.0, 0.0]        # D exponent
    assert feat.xyz[11].tolist() == [3.0, 1.0, 0.0]        # free format
    assert feat.shell['nodes'].tolist() == [[2, 9, 10, 3], [9, 11, 12, 10]]
    assert feat.shell['phi'].tolist() == [30.0, 0.0]
    assert feat.shell['thick'].tolist() == [0.5, 0.0]
    assert feat.sh3n['nodes'].tolist() == [[2, 9, 3]]
    assert (feat.sh3n['phi'][0], feat.sh3n['thick'][0]) == (15.0, 0.7)
    assert feat.brick['nodes'].tolist() == [[1, 2, 3, 4, 5, 6, 7, 8]]
    assert feat.brick['part'].tolist() == [2]


def test_features_parts_props(feat):
    r"""A part with its own mass and inertia, a shell property, and a solid property given as TYPE14.
    """
    assert feat.parts[3]['Irigid'] == 1 and feat.parts[3]['Mass'] == 2.5
    assert feat.parts[3]['Jzz'] == 3.0
    p = feat.props[1]
    assert (p['Ismstr'], p['P_thickfail'], p['Hm'], p['Dn']) == (2, 0.5, 0.01, 0.05)
    assert (p['N'], p['Istrain'], p['Thick'], p['Ashear']) == (5, 1, 1.5, 0.8333)
    s = feat.props[2]
    assert s['type'] == 'SOLID'                 # given as /PROP/TYPE14
    assert (s['Isolid'], s['Ismstr'], s['Icpre'], s['Inpts']) == (24, 4, 1, 222)
    assert (s['qa'], s['qb'], s['dtmin'], s['Icontrol']) == (1.1, 0.05, 1e-6, 1)


def test_features_materials(feat):
    r"""Elastic, Johnson-Cook (``Iflag = 1``) and tabulated materials of the
    feature deck, with functions."""
    assert feat.mats[1] == {'law': 'ELAST', 'title': 'elastic steel', 'unit_ID': 0,
                            'rho_I': 7.85e-9, 'rho_0': 0.0, 'E': 210000.0,
                            'nu': 0.3}
    m = feat.mats[2]                            # /MAT/LAW2 with Iflag = 1
    assert m['law'] == 'PLAS_JOHNS' and m['Iflag'] == 1
    assert (m['sig_y'], m['UTS'], m['eps_UTS']) == (250.0, 310.0, 0.12)
    assert 'a' not in m
    assert (m['rho_0'], m['Pmin'], m['c'], m['ICC'], m['T_max']) == (
        2.6e-9, -10.0, 0.01, 1, 1e30)
    t = feat.mats[3]
    assert t['law'] == 'PLAS_TAB' and t['N_funct'] == 2 and t['VP'] == 2
    assert t['fct_ID'].tolist() == [1, 2]
    assert t['Fscale_i'].tolist() == [1.0, 2.0]
    assert t['eps_dot_i'].tolist() == [0.0, 100.0]
    assert feat.functs[2]['x'].tolist() == [0.0, 0.1, 0.5]
    assert feat.functs[2]['y'].tolist() == [350.0, 450.0, 500.0]


def test_features_groups_surfaces(feat):
    r"""Node, shell and part groups, ranges, an included file and surface
    segments of the feature deck."""
    g = feat.groups['GRNOD']
    assert g[1]['ids'].tolist() == [1, 2, 3, 4, -3]
    assert g[2]['ranges'].tolist() == [[1, 4], [9, 12]]
    assert g[3]['type'] == 'PART' and g[3]['ids'].tolist() == [1, 2]
    assert g[9]['ids'].tolist() == [5, 6, 7, 8]             # from #include
    assert feat.groups['GRSHEL'][4]['ids'].tolist() == [1]
    assert feat.surfaces[1]['segments'].tolist() == [[1, 1, 2, 3, 4],
                                                     [2, 5, 6, 7, 0]]
    assert feat.includes[0].endswith('features_inc.inc')


def test_features_interfaces(feat):
    r"""Fields of the TYPE7 and TYPE25 interfaces of the feature deck against
    the values on its cards."""
    c = feat.interfaces[1]
    assert c['type'] == 'TYPE7'
    assert (c['grnd_ID'], c['surf_ID'], c['Istf'], c['Irem_i2']) == (1, 2, 4, 1)
    assert (c['Stfac'], c['Fric'], c['Gap_min'], c['Tstop']) == (1.0, 0.2, 0.01, 10.0)
    assert (c['IBC_x'], c['IBC_y'], c['IBC_z'], c['Inacti']) == (1, 1, 1, 6)
    assert (c['Ifric'], c['Iform'], c['C1'], c['C5']) == (1, 2, 0.1, 0.5)
    c = feat.interfaces[2]
    assert c['type'] == 'TYPE25' and c['Igap'] == 5 and c['Ithick'] == 1
    assert (c['Thick_s'], c['Thick_m']) == (1.2, 0.8)


def test_features_loads(feat):
    r"""Rigid body, boundary conditions, imposed motions and controls of the
    feature deck match its cards.

    The two keywords that the reader does not know are listed in ``unknown``."""
    r = feat.rbodies[1]
    assert (r['node_ID'], r['Mass'], r['Ifail'], r['FN'], r['expT']) == (
        7, 1.5, 1, 100.0, 2.0)
    assert feat.bcs[1]['dofs'].tolist() == [True, False, True, False, True, False]
    assert feat.inivel[1]['type'] == 'ROT' and feat.inivel[1]['Tstart'] == 0.5
    d = feat.impdisp[1]
    assert (d['fct_ID'], d['Dir'], d['grnd_ID'], d['Fscale_y'], d['Tstop']) == (
        1, 'Z', 3, 2.0, 1e30)
    assert feat.impvel[2]['Dir'] == 'XX' and feat.impvel[2]['Fscale_y'] == -1.0
    assert feat.controls['DEF_SOLID']['Isolid'] == 14
    assert feat.controls['DEF_SHELL']['Ish3n'] == 30
    assert feat.controls['ANALY']['Iparith'] == 1
    assert [u['keyword'] for u in feat.unknown] == ['/INIVEL/AXIS/2',
                                                    '/RWALL/PLANE/1']


# ---------------------------------------------------------------- edge cases

def _deck(tmp_path, body, version=2026):
    p = tmp_path / 'm_0000.rad'
    p.write_text('/BEGIN\nm\n%10d\n\n\n' % version + body)
    return p


def test_prop_solid_before_2023(tmp_path):
    r"""``/PROP/SOLID`` of a version 2019 deck is read with the older card layout."""
    body = ('/PROP/SOLID/1\nold\n' + '%10d%10d%20d' % (14, 4, 1) + '\n'
            + '%20s%20s' % ('1.1', '0.05') + '\n' + '%20s%10d%10d' % ('1e-6', 1, 2)
            + '\n')
    d = _read(_deck(tmp_path, body, 2019))
    p = d.props[1]
    assert (p['Isolid'], p['Ismstr'], p['Icpre']) == (14, 4, 1)
    assert (p['dtmin'], p['Istrain'], p['Imod']) == (1e-6, 1, 2)


def test_bad_card_reports_line(tmp_path):
    r"""A number that cannot be read raises ``RadiossReadError`` with the file,
    the line and the keyword."""
    p = _deck(tmp_path, '/NODE\n         1                 abc\n')
    with pytest.raises(RadiossReadError, match=r'm_0000.rad:6: /NODE'):
        read_starter(p)


def test_duplicate_identifier_warns(tmp_path):
    r"""A function defined twice gives a warning, and the last definition is kept."""
    p = _deck(tmp_path, '/FUNCT/1\nf\n%20s%20s\n/FUNCT/1\ng\n%20s%20s\n'
              % ('0', '1', '0', '2'))
    with pytest.warns(RadiossWarning, match='defined twice'):
        d = read_starter(p)
    assert d.functs[1]['title'] == 'g'


def test_missing_include_warns(tmp_path):
    r"""An ``#include`` of a file that does not exist gives a warning."""
    p = _deck(tmp_path, '#include nothere.inc\n')
    with pytest.warns(RadiossWarning, match='not found'):
        read_starter(p)


def test_node_index_missing(feat):
    r"""``node_index`` maps node identifiers to rows; an unknown identifier raises ``KeyError``."""
    assert feat.node_index([12, 1]).tolist() == [11, 0]
    with pytest.raises(KeyError):
        feat.node_index([99])


# ---------------------------------------------------------------- optional inputs

@pytest.mark.skipif(not os.path.isfile(os.environ.get('CRASHPROOF_RADIOSS_TUBE', '')),
                    reason='CRASHPROOF_RADIOSS_TUBE not set')
def test_full_tube_deck():
    r"""The full crash-tube deck is read with its known numbers of nodes,
    shells, parts and rigid bodies."""
    d = _read(os.environ['CRASHPROOF_RADIOSS_TUBE'])
    assert len(d.node_id) == 34999
    assert len(d.shell['id']) == 34976
    assert len(d.parts) == 3 and len(d.rbodies) == 3
    assert d.interfaces[1]['Fric'] == 0.25
    d.node_index(d.shell['nodes'])


@pytest.mark.skipif(not os.path.isdir(os.environ.get('CRASHPROOF_OPENRADIOSS_QA', '')),
                    reason='CRASHPROOF_OPENRADIOSS_QA not set')
def test_openradioss_qa_decks():
    r"""All starter decks of an OpenRadioss QA directory are read without an
    error; no value is checked."""
    files = glob.glob(os.path.join(os.environ['CRASHPROOF_OPENRADIOSS_QA'], '**',
                                   '*_0000.rad'), recursive=True)
    assert files
    for f in files:
        _read(f)


def test_layered_and_thick_shell_properties(tmp_path):
    r"""Sandwich, composite and thick-shell properties, with the COMPSH material, match their cards.

    The TYPE10 property is written by the test, with its angles on two lines."""
    from crashproof.radioss import read_starter
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RadiossWarning)
        d = read_starter(os.path.join(DATA, 'SANDWTHICK2_0000.rad'))
        t = read_starter(os.path.join(DATA, 'AL_MEMBRANE_0000.rad'))
    p = d.props[1]
    assert p['type'] == 'SH_SANDW' and p['N'] == 4 and p['Thick'] == 2. and p['Vx'] == 1.
    assert [ly['phi'] for ly in p['layers']] == [0., 90., 45., -45.]
    assert all(ly['thick'] == 0.25 and ly['mat_ID'] == 1 for ly in p['layers'])
    m = d.mats[1]
    assert m['law'] == 'COMPSH' and (m['E11'], m['E22'], m['NU12'], m['G12']) == (40., 10., 0.3, 4.)
    assert (m['sig_1yt'], m['sig_12yt'], m['b'], m['n'], m['Wpref']) == (0.5, 0.06, 0.3, 0.5, 1e-3)
    q = t.props[1]
    assert q['type'] == 'TSHELL' and (q['Isolid'], q['Ismstr'], q['Inpts']) == (15, 4, 5)
    # /PROP/TYPE10 (SH_COMP) with its angles on two lines
    txt = open(os.path.join(DATA, 'SANDWTHICK2_0000.rad')).read()
    i, j = txt.index('/PROP/SH_SANDW/1'), txt.index('/PART/1')
    f = lambda x: '%20s' % x
    comp = ('/PROP/TYPE10/1\ncomp\n' + '%10d%10d' % (1, 4) + '\n' + f(0) * 5 + '\n'
            + '%10d%10d' % (6, 0) + f(1.0) + '\n' + f(1.) + f(0.) + f(0.) + '\n'
            + ''.join(f(a) for a in (0, 90, 45, -45, 0)) + '\n' + f(90) + '\n')
    (tmp_path / 'C_0000.rad').write_text(txt[:i] + comp + txt[j:])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RadiossWarning)
        c = read_starter(str(tmp_path / 'C_0000.rad'))
    assert c.props[1]['type'] == 'SH_COMP' and c.props[1]['Phi'] == [0, 90, 45, -45, 0, 90]


def test_sh3n_columns(tmp_path):
    r"""Angle and thickness of ``/SH3N`` in columns 61-80 and 81-100, as OpenRadioss reads them

    Numbers over the whole 20 columns (case ``cards`` of ``verif/crash/conventions``, where the masses printed
    by the starter show the same columns). A layout shifted by ten columns joins digits of both fields."""
    lines = open(FEAT).read().split('\n')
    k = lines.index('/SH3N/1') + 1
    lines[k] = lines[k][:40] + ' ' * 20 + '15.23456789012345678' + '0.712345678901234567'
    p = tmp_path / 'wide_0000.rad'
    p.write_text('\n'.join(lines))
    d = _read(str(p))
    assert (d.sh3n['phi'][0], d.sh3n['thick'][0]) == (15.23456789012345678, 0.712345678901234567)
