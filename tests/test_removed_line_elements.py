r"""Removed trusses and beams whose two nodes meet

A removed element goes on moving with its nodes, and these can come to the same place: both pressed on one rigid wall, for example.
The element then has no direction. It must not send NaN to the nodes, which living elements share, and must stay finite when the nodes part."""
import os
import sys

import numpy as np
import pytest
import torch

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from test_fused_line import CASES

from crashproof.explicit.fused_shell import fuse_model
from crashproof.explicit.model import CrashModel
from crashproof.explicit.solver import CrashSolver


@pytest.mark.parametrize('version', ['torch', 'compiled'])
@pytest.mark.parametrize('name', ['t_el', 't_gap', 't_jc', 't_rate', 't_heat', 'b_el', 'b_euler', 'b_rel', 'b_pl', 'b_fail', 'b_b31_pl', 'b_sec_el',
                                  'f_el', 'f_rate', 'f_fail', 'f_sec_b31', 's4_lin', 's13_lin'])
def test_nodes_meet(name, version):
    X = np.array([[0., 0., 0.], [50., 0., 0.], [0., 40., 0.], [50., 40., 3.], [0., 80., 0.], [50., 80., 0.]])
    blk = CASES[name](np.arange(6).reshape(-1, 2))
    if getattr(blk, 'release', None) is not None:
        blk.set_release(np.zeros((3, 2, 3), bool))
    rot = not name.startswith(('t_', 's4'))
    m = CrashModel(X0=X, rot=np.ones(6, bool) if rot else None, blocks=[blk], T=1e3)
    if version == 'compiled':
        fuse_model(m, strict=True)
    s = CrashSolver(m)
    blk, dt = m.blocks[0], 1e-3
    s.v[1] = torch.tensor([.5, .1, 0.], dtype=torch.float64)          # the first element is alive and strained
    for i in range(12):
        if i == 3:
            blk.active[1] = False
            if torch.is_tensor(getattr(blk, 'off', None)):
                blk.off[1] = 0.
        s.u = s.u + dt * s.v
        if 5 <= i < 8:
            s.u[3] = s.X0[2] + s.u[2] - s.X0[3]                       # the nodes of the removed element meet
        elif i == 8:
            s.u[3] = 0.
        s.fint = torch.zeros_like(s.X0)
        s.mint = torch.zeros_like(s.X0)
        blk.forces(s, dt)
        f = torch.cat((s.fint, s.mint), 1)
        assert torch.isfinite(f).all(), i
        assert i < 5 or not f[2:4].any(), i
    assert name == 't_gap' or float(s.fint[1].abs().max()) > 0.       # the gap leaves a pulled truss without force
    for k in ('eint', 'edis', 'edamp', 'epsp', 'F'):
        v = getattr(blk, k, None)
        assert not torch.is_tensor(v) or torch.isfinite(v).all(), k
