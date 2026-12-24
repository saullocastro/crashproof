"""VTK output (:mod:`crashproof.explicit.vtk_out`): files written during a run load back with the
values of the solver.

A clamped shell strip of J2 Johnson-Cook shells is loaded into plasticity, one element is marked
eroded; the ``.vtu`` files (binary and ascii) are read back by the reader of the module (an
independent XML/base64 parser, no VTK needed): points = X0 + u exactly, cell types and
connectivity, thickness, plastic strain, active flag; the ``.pvd`` lists the series with their
times. An OpenRadioss deck with a rigid body (QA ``box1_42``) is written when available.
"""
import os
import sys
import warnings
import xml.etree.ElementTree as ET

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from crashproof.explicit.model import Amplitude, CrashModel, Load, Prescribed  # noqa: E402
from crashproof.explicit.plane_stress import J2JohnsonCookPlaneStress  # noqa: E402
from crashproof.explicit.sensors import Controls  # noqa: E402
from crashproof.explicit.shell4 import Shell4  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402
from crashproof.explicit.vtk_out import (VTK_QUAD, VTKWriter, read_pvd, read_vtu, write_vtu)  # noqa: E402


def _strip():
    from test_sections import strip
    X, conn = strip()
    mat = J2JohnsonCookPlaneStress.from_radioss(70., 0.33, 2.7e-6, a=0.1, b=0.2, n=0.3)
    blk = Shell4(conn, 1.0, mat, N=3, ithick=True)
    clamp = np.nonzero(X[:, 0] == 0.)[0]
    tip = np.nonzero(X[:, 0] == 40.)[0]
    m = CrashModel(X0=X, rot=np.ones(len(X), bool), blocks=[blk], T=0.4,
                   loads=[Load(nodes=tip, dof=0, value=1.5 / len(tip), amplitude=Amplitude('smooth', T=0.3))],
                   prescribed=[Prescribed(nodes=clamp, dofs=(0, 1, 2, 3, 4, 5))])
    return CrashSolver(m), blk, conn


def test_vtu_series_roundtrip(tmp_path):
    r"""Files written during a run are read back with the values of the solver, bitwise.

    Points, displacements, cells, thickness, plastic strain and the active flag of the last binary
    file are compared, and points and plastic strain of an ascii file. The ``.pvd`` lists six files
    up to the end time, and the header is that of an unstructured grid."""
    s, blk, conn = _strip()
    w = VTKWriter(str(tmp_path), 'strip', dt=0.1)
    Controls(s, [w]).run()
    blk.active[3] = False
    w.write(s)
    ent = read_pvd(str(tmp_path / 'strip.pvd'))
    assert len(ent) == 6 and ent[0][0] == 0. and abs(ent[-1][0] - 0.4) < 1e-12
    d = read_vtu(ent[-1][1])
    assert np.array_equal(d['points'], (s.X0 + s.u).numpy())
    assert np.array_equal(d['point_data']['U'], s.u.numpy())
    assert np.array_equal(d['types'], np.full(len(conn), VTK_QUAD))
    assert np.array_equal(d['connectivity'].reshape(-1, 4), conn)
    assert np.array_equal(d['offsets'], 4 * np.arange(1, len(conn) + 1))
    cd = d['cell_data']
    assert cd['active'].tolist() == [0 if e == 3 else 1 for e in range(len(conn))]
    assert np.array_equal(cd['thickness'], blk.thk.numpy())
    peeq = blk.sv[..., 0].max(1).values.numpy()
    assert np.array_equal(cd['PEEQ'], peeq) and peeq.max() > 1e-3     # plastic near the clamp
    assert cd['S'].shape == (len(conn), 3) and np.isfinite(cd['Mises']).all()
    assert d['field_data']['TIME'][0] == s.t
    # ascii: same values
    write_vtu(s, str(tmp_path / 'a.vtu'), encoding='ascii')
    a = read_vtu(str(tmp_path / 'a.vtu'))
    assert np.array_equal(a['points'], d['points'])
    assert np.array_equal(a['cell_data']['PEEQ'], cd['PEEQ'])
    # well-formed XML with the VTK header
    r = ET.parse(ent[-1][1]).getroot()
    assert r.get('type') == 'UnstructuredGrid' and r.get('byte_order') == 'LittleEndian'


def test_vtu_radioss_deck(tmp_path):
    r"""A ``.vtu`` of the OpenRadioss QA deck ``box1_42`` has all nodes and elements of the model.

    The plastic strain is finite after 50 increments; its values are not compared. The test is
    skipped without the deck."""
    qa = os.path.expanduser('~/repos/ext/openradioss_qa/runs/CRASH_crashsection_box1_42')
    if not os.path.exists(qa):
        pytest.skip('QA deck not available')
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'verif', 'crash'))
    import run_rad
    from crashproof.explicit.from_radioss import model_from_radioss
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m = model_from_radioss(os.path.join(qa, 'BOX1BL_0000.rad'), os.path.join(qa, 'BOX1BL_0001.rad'),
                               strict=False)
    s = run_rad.solver_from_radioss(m)
    for _ in range(50):
        s.step()
    d = read_vtu(write_vtu(s, str(tmp_path / 'box.vtu')))
    ne = sum(len(b.conn) for b in m.blocks)
    assert len(d['types']) == ne and len(d['points']) == m.nn
    assert np.isfinite(d['cell_data']['PEEQ']).all()
