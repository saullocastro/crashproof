r"""Hand-over file version 2 (contact data): format, export, initial contact forces (CPU)"""
import math
import warnings

import numpy as np
import pytest
import torch

from crashproof.explicit.model import CrashModel, Prescribed, Load
from crashproof.explicit.beam import Beam
from crashproof.explicit.solver import CrashSolver
from crashproof.explicit.damping import RayleighDamping, add_damping
from crashproof.explicit.contact import Surface, Type7
from crashproof.explicit import handover as ho
from crashproof.explicit.handover import (PreloadState, apply_state, read_state,
                                          state_from_solver, write_state)

E, NU, RHO = 210000., 0.3, 7.85e-9
D = 8.
A = math.pi * D * D / 4
I = math.pi * D ** 4 / 64
NE, L, GAP = 4, 20., 0.5


def two_bolts(kseg=E, F=(1e4, 6e3), T=3e-4, fric=0.):
    r"""Two clamped beams (axis z) pushed by ``F`` into a fixed plate of two segments (Type7):
    bolt 1 on the shared edge of the segments (two pairs with the OpenRadioss projection),
    bolt 2 inside segment 2. Top nodes: 4 and 9; plate nodes 10..15."""
    X = np.zeros((2 * (NE + 1) + 6, 3))
    for b, x in enumerate((0., 2.5)):
        X[b * (NE + 1):(b + 1) * (NE + 1), 0] = x
        X[b * (NE + 1):(b + 1) * (NE + 1), 2] = np.linspace(0, L, NE + 1)
    pl = 2 * (NE + 1)
    X[pl:] = [[-5., -5., L + GAP], [0., -5., L + GAP], [5., -5., L + GAP],
              [-5., 5., L + GAP], [0., 5., L + GAP], [5., 5., L + GAP]]
    conn = np.r_[np.c_[np.arange(NE), np.arange(1, NE + 1)],
                 np.c_[np.arange(NE + 1, 2 * NE + 1), np.arange(NE + 2, 2 * NE + 2)]]
    blk = Beam(conn, A, I, I, 2 * I, E, NU, RHO)
    blk.elem_id = np.arange(1, 2 * NE + 1)
    rot = np.zeros(len(X), bool)
    rot[:pl] = True
    plate = Surface(np.array([[pl, pl + 1, pl + 4, pl + 3], [pl + 1, pl + 2, pl + 5, pl + 4]]),
                    thick=0., kseg=kseg)
    tops = np.array([NE, 2 * NE + 1])
    ct = Type7(tops, plate, gap_min=GAP, vis_s=0., fric=fric, iform=2 if fric else 1)
    ct.name = 'BOLTS/PLATE'
    m = CrashModel(X, rot=rot, blocks=[blk], contacts=[ct], T=T,
                   loads=[Load(tops[:1], 2, F[0]), Load(tops[1:], 2, F[1])],
                   added_mass=np.r_[np.zeros(pl), np.full(6, 1e-5)])
    m.prescribed.append(Prescribed(np.array([0, NE + 1]), (0, 1, 2, 3, 4, 5)))
    m.prescribed.append(Prescribed(np.arange(pl, pl + 6), (0, 1, 2)))
    m.prescribed.append(Prescribed(tops, (0, 1, 3, 4, 5)))
    return m, blk, ct


@pytest.fixture(scope='module')
def preloaded():
    r"""Static preloaded state of :func:`two_bolts` (penalty ``kseg = E``)"""
    m, blk, ct = two_bolts()
    add_damping(m, RayleighDamping(alpha=2e5))
    s = CrashSolver(m)
    s.run()
    assert s.E['ALLKE'] < 1e-12 * s.E['ALLIE']
    return s, blk, ct


def _fz(s):
    return -s.fcont[[NE, 2 * NE + 1], 2].numpy()


# ---------------------------------------------------------------------------------- format
def _toy_state(version=2):
    st = PreloadState(nodes=dict(id=np.array([1, 2, 3]), u=np.zeros((3, 3))),
                      attrs=dict(source='test', version=version))
    if version == 2:
        st.contact['S1-M1'] = dict(node_id=np.array([2, 3]), gap=np.array([-1e-3, 0.2]),
                                   force=np.array([5., 0.]), normal=np.array([[0, 0, 1.]] * 2),
                                   main_element=np.array([7, 7]), xi=np.zeros((2, 2)))
        st.contact_attrs['S1-M1'] = dict(secondary='S1', main='M1', formulation='toy')
    return st


@pytest.mark.parametrize('ext', ['.h5', '.npz'])
def test_v2_round_trip_format(tmp_path, ext):
    r"""A version 2 state written to HDF5 or npz and read back has the same contact arrays,
    attributes and version, exactly."""
    st = _toy_state()
    write_state(tmp_path / ('a' + ext), st)
    r = read_state(tmp_path / ('a' + ext))
    assert int(np.asarray(r.attrs['version'])) == 2
    assert set(r.contact) == {'S1-M1'}
    for k, v in st.contact['S1-M1'].items():
        np.testing.assert_array_equal(r.contact['S1-M1'][k], v)
    assert r.contact_attrs['S1-M1'] == dict(secondary='S1', main='M1', formulation='toy')
    np.testing.assert_array_equal(r.contact_force('S1-M1'), [5., 0.])


@pytest.mark.parametrize('ext', ['.h5', '.npz'])
def test_v1_file_still_read(tmp_path, ext):
    r"""A version 1 file (no contact/) reads as a version 2 state without contact"""
    p = tmp_path / ('v1' + ext)
    st = _toy_state(1)
    if ext == '.npz':
        np.savez(p, **st.flat(), **{'attrs/version': np.asarray(1), 'attrs/format':
                                    np.asarray(ho.FORMAT)})
    else:
        import h5py
        with h5py.File(p, 'w') as f:
            f.attrs['format'], f.attrs['version'] = ho.FORMAT, 1
            for k, v in st.flat().items():
                f.create_dataset(k, data=v)
    r = read_state(p)
    assert r.contact == {} and int(np.asarray(r.attrs['version'])) == 1
    np.testing.assert_array_equal(r.nodes['id'], [1, 2, 3])


def test_npz_attribute_spellings_and_checks(tmp_path):
    r"""npz group attributes as ``contact/<pair>/@name`` (bytes, as from Python 2), force from
    pressure * area, the shape and sign checks, an unknown version"""
    p = tmp_path / 'b.npz'
    np.savez(p, **{'nodes/id': np.array([1]), 'nodes/u': np.zeros((1, 3)),
                   'contact/P/node_id': np.array([1]), 'contact/P/gap': np.array([-1e-4]),
                   'contact/P/pressure': np.array([2.]), 'contact/P/area': np.array([3.]),
                   'contact/P/@secondary': np.array(b'SEC'), 'attrs/version': np.asarray(2)})
    r = read_state(p)
    assert r.contact_attrs['P']['secondary'] == 'SEC'
    np.testing.assert_allclose(r.contact_force('P'), [6.])
    bad = _toy_state()
    bad.contact['S1-M1']['normal'] = np.zeros((2, 2))
    with pytest.raises(ValueError, match='shape'):
        write_state(tmp_path / 'c.npz', bad)
    bad = _toy_state()
    bad.contact['S1-M1']['force'] = np.array([-1., 0.])
    with pytest.raises(ValueError, match='negative'):
        write_state(tmp_path / 'c.npz', bad)
    bad = _toy_state()
    del bad.contact['S1-M1']['gap']
    with pytest.raises(ValueError, match='gap'):
        write_state(tmp_path / 'c.npz', bad)
    np.savez(tmp_path / 'd.npz', **{'nodes/id': np.array([1]), 'nodes/u': np.zeros((1, 3)),
                                    'attrs/version': np.asarray(3)})
    with pytest.raises(ValueError, match='version 3'):
        read_state(tmp_path / 'd.npz')


# ---------------------------------------------------------------------------------- export
def test_state_from_solver_writes_contact(preloaded, tmp_path):
    r"""The contact group exported from the preloaded bolts has the names, nodes and forces of the
    solver (1e-12 relative).

    The gaps are negative and smaller than the contact gap in size, the normals point along `-z`
    (1e-12), and the forces are unchanged after writing and reading the file."""
    s, blk, ct = preloaded
    st = state_from_solver(s)
    d = st.contact['BOLTS-PLATE']
    assert st.contact_attrs['BOLTS-PLATE']['secondary'] == 'BOLTS'
    assert st.contact_attrs['BOLTS-PLATE']['main'] == 'PLATE'
    np.testing.assert_array_equal(d['node_id'], [NE, 2 * NE + 1])
    np.testing.assert_allclose(d['force'], _fz(s), rtol=1e-12)
    assert (d['gap'] < 0).all() and (d['gap'] > -GAP).all()
    np.testing.assert_allclose(d['normal'][:, 2], -1., atol=1e-12)   # main -> secondary: -z
    write_state(tmp_path / 's.npz', st)
    r = read_state(tmp_path / 's.npz')
    np.testing.assert_array_equal(r.contact['BOLTS-PLATE']['force'], d['force'])


# ---------------------------------------------------------------------------------- import
@pytest.mark.parametrize('kfac', [10., 0.1, 1.])
def test_import_forces_hold_with_another_penalty(preloaded, kfac):
    r"""A state of one penalty imported into a model with another penalty stiffness: with the
    contact data (v2) the contact forces of the file hold at t = 0 (round-off) and the model stays
    at rest; without them (v1) the forces differ and the model moves"""
    s, blk, ct = preloaded
    st = state_from_solver(s)
    F0 = st.contact['BOLTS-PLATE']['force']
    out = {}
    for v2 in (True, False):
        m2, blk2, ct2 = two_bolts(kseg=E * kfac, T=1e-4)
        hook = apply_state(m2, st, contact=v2)
        s2 = CrashSolver(m2)
        f0 = _fz(s2)
        E0 = s2.E['ALLIE'] + ct2.energy
        assert s2.E['ALLCT'] == ct2.energy            # booked at t = 0 (zero for v1)
        s2.run()
        out[v2] = (f0, s2, hook, E0, ct2, blk2)
    f0, s2, hook, E0, ct2, blk2 = out[True]
    np.testing.assert_allclose(f0, F0, rtol=1e-10)
    r = hook.report['contact'][0]
    assert r['force_t0'] == pytest.approx(F0.sum(), rel=1e-10)
    # penetration q of the force F = n k q g / (g - q) (n pairs of stiffness k = kseg / 2): the offset is the
    # difference between the two penalties
    pen = lambda kseg: F0 * GAP / (np.array([2., 1.]) * 0.5 * kseg * GAP + F0)
    off = pen(E * kfac) - pen(E)
    np.testing.assert_allclose(ct2.passes[0].pimp.numpy(), off, rtol=1e-9, atol=1e-12 * GAP)
    assert r['lost_nodes'] == 0 and r['offset_over_gap'] == pytest.approx(np.abs(off).max() / GAP, rel=1e-9, abs=1e-12)
    assert s2.E['ALLKE'] < 1e-9 * E0
    np.testing.assert_allclose(blk2.F[:, 0].numpy(), blk.F[:, 0].numpy(), rtol=1e-6)
    # energy balance from t = 0: the elastic energy of the offset penalty is in ALLCT
    assert ct2.energy > 0
    bal = s2.E['ALLKE'] + s2.E['ALLIE'] + s2.E['ALLCT'] - s2.E['ALLWK']
    assert abs(bal - E0) < 1e-6 * E0
    if kfac != 1.:
        f1, s1 = out[False][0], out[False][1]
        assert np.abs(f1 / F0 - 1).max() > 0.1
        assert s1.E['ALLKE'] > 1e3 * max(s2.E['ALLKE'], 1e-30)
    else:   # same penalty: the offsets vanish to round-off
        assert r['offset_max'] < 1e-12 * GAP


def test_import_with_friction_closest_projection(preloaded):
    r"""Friction (incremental): one pair per node (closest projection), forces of the file at t = 0"""
    s, blk, ct = preloaded
    st = state_from_solver(s)
    m2, blk2, ct2 = two_bolts(kseg=3 * E, T=5e-5, fric=0.2)
    apply_state(m2, st)
    s2 = CrashSolver(m2)
    np.testing.assert_allclose(_fz(s2), st.contact['BOLTS-PLATE']['force'], rtol=1e-10)


def test_offset_dropped_when_contact_opens(preloaded):
    r"""The bolts pulled away: the offset is dropped once the nodes leave contact"""
    s, blk, ct = preloaded
    st = state_from_solver(s)
    m2, blk2, ct2 = two_bolts(kseg=0.1 * E, F=(-1.5e5, -1.5e5), T=2e-4)
    add_damping(m2, RayleighDamping(alpha=2e5))
    apply_state(m2, st)
    s2 = CrashSolver(m2)
    assert ct2.passes[0].pimp is not None and float(ct2.passes[0].pimp.max()) > 0
    s2.run()
    assert ct2.passes[0].pimp is None
    assert float(s2.fcont.abs().max()) == 0.


def test_gap_only_warns_and_uses_own_penalty(preloaded):
    r"""A contact group without forces gives a warning, and the penalty of the model acts on the
    overclosure of the state.

    The penalty is that of the exporting model, so the force of bolt 2 (one contact pair) equals the
    force of the state (1e-10 relative)."""
    s, blk, ct = preloaded
    st = state_from_solver(s)
    del st.contact['BOLTS-PLATE']['force']
    m2, blk2, ct2 = two_bolts(T=1e-5)
    with pytest.warns(UserWarning, match='no force'):
        hook = apply_state(m2, st)
    s2 = CrashSolver(m2)
    r = hook.report['contact'][0]
    assert r['force_file'] is None
    # bolt 2 (one pair): the own penalty at the file's overclosure = the force of the state
    assert _fz(s2)[1] == pytest.approx(_fz(s)[1], rel=1e-10)


def test_matching_and_fallback(preloaded):
    r"""A contact group is matched by its attributes, by its name or by its nodes, and not matched
    when none agrees.

    A contact of an unsupported type gives a warning and its group is reported as not applied."""
    s, blk, ct = preloaded
    st = state_from_solver(s)
    # renamed group: matched by its attributes; then by the nodes when the attributes are absent
    st.contact['X'] = st.contact.pop('BOLTS-PLATE')
    st.contact_attrs['X'] = st.contact_attrs.pop('BOLTS-PLATE')
    m2, blk2, ct2 = two_bolts(T=1e-5)
    assert ho._match_contact(m2.contacts, 'X', st.contact_attrs['X'], np.array([NE])) is ct2
    assert ho._match_contact(m2.contacts, 'BOLTS-PLATE', {}, np.array([], np.int64)) is ct2
    assert ho._match_contact(m2.contacts, 'X', {}, np.array([NE, 2 * NE + 1])) is ct2
    assert ho._match_contact(m2.contacts, 'X', {}, np.array([0, 1])) is None

    class Other:
        name = 'BOLTS/PLATE'
        secondary_np = np.array([NE, 2 * NE + 1])
    m3, _, _ = two_bolts(T=1e-5)
    m3.contacts = [Other()]
    with pytest.warns(UserWarning, match='Type7, Type24 and Type25 contacts only'):
        hook = apply_state(m3, st)
    assert hook.contact_report[0]['applied'] is False
