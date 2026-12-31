r"""
Virtual thickness ``Thick`` of ``/PART`` (:mod:`test_radioss_part_thick`)
================================================================================

The Radioss Reference Guide (``/PART``) gives ``Thick`` to the gap of the interfaces only: the mass, the
stiffness and the contact stiffness of the elements keep the thickness of the property.
"""
import numpy as np
import pytest
import torch

from crashproof.explicit.solver import CrashSolver
from test_from_radioss import build, f20, i10, write_deck


def _deck(tmp_path, name, thick, extra=(), card=''):
    r"""The deck of test_from_radioss with ``Thick`` on the plate (part 1, property 1.5 mm) and optionally a
    thickness on the card of its first shell"""
    d = tmp_path / name
    d.mkdir()
    st = write_deck(str(d), extra_starter=extra)
    txt = open(st).read()
    old = '/PART/1\nplate\n' + i10(1) + i10(1) + i10(0)
    assert old in txt
    txt = txt.replace(old, old + (f20(thick) if thick else ''))
    if card:
        row = i10(1) + i10(1) + i10(2) + i10(5) + i10(4)
        assert row + '\n' in txt
        txt = txt.replace(row + '\n', row + ' ' * 30 + f20(card) + '\n')
    open(st, 'w').write(txt)
    return build(st)


LINES = ('/LINE/SURF/21', 'edges', i10(8), '/LINE/SURF/22', 'pads', i10(9))


def test_mass_and_section_keep_the_property(tmp_path):
    r"""``Thick`` = 0.5 on a plate of 1.5 mm: thickness and mass of the elements, and the contact stiffness, are those
    of the property; only the gap of the interfaces follows ``Thick``"""
    a, b = _deck(tmp_path, 'a', 0.), _deck(tmp_path, 'b', 0.5)
    ba, bb = a.blocks[0], b.blocks[0]
    assert np.allclose(ba.t0, 1.5) and np.array_equal(np.asarray(ba.t0), np.asarray(bb.t0))
    ma, mb = (CrashSolver(m).mass for m in (a, b))
    assert torch.equal(ma, mb) and float(ma.sum()) > 0
    for iid in (1, 2):
        ca, cb = a.radioss.interfaces[iid], b.radioss.interfaces[iid]
        sa, sb = (c.main_surf if iid == 1 else c.surf1 for c in (ca, cb))
        ia = np.asarray(sa.thick_np)
        ib = np.asarray(sb.thick_np)
        assert (ia == 1.5).sum() == 2 and (ib == 0.5).sum() == 2 and not (ib == 1.5).any()
        assert np.array_equal(np.asarray(sa.kseg_np), np.asarray(sb.kseg_np))
    assert any('/PART/1' in n and 'Thick' in n for n in b.radioss.notes)
    assert not any('Thick' in n for n in a.radioss.notes)


def test_card_of_the_element_wins(tmp_path):
    r"""A thickness on the ``/SHELL`` card counts for the element and for its gap"""
    m = _deck(tmp_path, 'c', 0.5, card=2.)
    assert np.allclose(np.asarray(m.blocks[0].t0), [2., 1.5])
    s = m.radioss.interfaces[1].main_surf
    assert np.allclose(np.sort(np.asarray(s.thick_np)), [0.5, 2.])


def test_lines_of_shell_edges(tmp_path):
    r"""``/LINE/SURF``: size of the edges from ``Thick``, stiffness ``E t`` with the thickness of the property"""
    from crashproof.explicit.from_radioss import _lines_from_deck
    from crashproof.radioss import read_starter
    import crashproof.explicit.from_radioss as fr
    seen = {}
    keep = fr._node_shell_surface

    def spy(nodes, ctx, name):
        seen['ctx'] = ctx
        return keep(nodes, ctx, name)
    fr._node_shell_surface = spy
    try:
        m = _deck(tmp_path, 'm', 0.5, extra=LINES)
    finally:
        fr._node_shell_surface = keep
    st = str(tmp_path / 'm' / 'FEAT_0000.rad')
    with pytest.warns(Warning):
        deck = read_starter(st)
    ln = _lines_from_deck(deck, 21, seen['ctx'])
    assert np.allclose(np.asarray(ln.size_np), 0.5)
    assert np.allclose(np.asarray(ln.k_np), 210. * 1.5)
    assert m is not None
