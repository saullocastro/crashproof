r"""Device-time mode and CUDA graphs with the compiled Shell3, anisotropic shells, foams and honeycombs.

The device-time mode allows fixed supports only, so the plate of ``verif/crash/fused/check_shell3_aniso.py`` and the
foam blocks of ``check_foam.py`` are not pulled or pressed by a prescribed motion here: they start with a velocity
that grows linearly from the fixed edge or face. The device-time increment is compared with the default one, and
(CUDA) its replay from graphs with the eager increment, in every state of the solver and of the blocks.
"""
import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'verif', 'crash', 'fused'))

c3 = pytest.importorskip('check_shell3_aniso')
import check_foam  # noqa: E402
from crashproof.explicit import fused_shell  # noqa: E402
from crashproof.explicit.model import Prescribed  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a GPU')
SHELLS = ['t_jc', 't_fmulti', 't_tsai_wu', 't_ccf3d', 't_plydamage', 't_jc+dtdel', 'm_ftab3', 'q_hill', 'q_hill_fjc',
          'q_b89_multi', 'b_yld_duc', 't_hill_fld', 'q_yld_soft0', 'q_tab_eps_f']
FOAMS = ['h_f0rate', 'box_f4', 'box_f0', 'box_cglob', 'box_cfail', 't_f4', 't_c12', 't_cfail']
#: cases in which elements are deleted in the N increments
DELETED = [k for k in SHELLS if k not in ('q_hill', 'q_yld_soft0')] + ['box_cfail', 't_cfail']
N = 300
BLOCK = ('sig', 'sv', 'thk', 'off', 'tau', 'eint', 'ehg', 'edis', 'edmd', 'Nres', 'Mres', 'Qres', 'active')


def model(name):
    if name in SHELLS:
        m = c3.build(name)
        fused_shell.fuse_model(m, strict=True)
        x, v = m.X0[:, 0], np.array([240., 60., 80.])
    else:
        m = check_foam.CASES[name](True)
        x, v = m.X0[:, 2], np.array([3e4, 0., -1.6e5]) * (4. if 'fail' in name else 1.)
    fixed = [p for p in m.prescribed if p.kind == 'fixed']
    m.prescribed = [Prescribed(p.nodes, p.dofs) for p in fixed]
    m.v0 = ((x - x.min()) / (x.max() - x.min()))[:, None] * v
    m.T = 1e3 * m.T
    return m


def run(name, device, **kw):
    s = CrashSolver(model(name), device=device, **kw)
    for _ in range(N):
        s.step()
    out = {k: getattr(s, k) for k in ('u', 'v', 'w', 'th', 'a', 'rf', 'fint')}
    for i, b in enumerate(s.model.blocks):
        out.update({'%d.%s' % (i, k): getattr(b, k) for k in BLOCK if torch.is_tensor(getattr(b, k, None))})
    out['E'] = torch.tensor([float(s.E[k]) for k in sorted(s.E)] + [float(s.t), float(s.dt)])
    return s, {k: v.detach().cpu().clone() for k, v in out.items()}


def _deleted(o):
    return sum(int((~v.bool()).sum()) for k, v in o.items() if k.endswith('.active'))


@pytest.mark.parametrize('name', SHELLS + FOAMS)
def test_device_time(name):
    r"""The device-time increment equals the default increment for the compiled blocks, on the CPU.

    After ``N`` increments the displacements and the energies agree to 1e-9 of their largest value (the
    time step is summed on the device in one run and in Python in the other), and the same number of
    elements is deleted, more than zero exactly in the cases of ``DELETED``."""
    (a, x), (b, y) = run(name, 'cpu', device_time=False), run(name, 'cpu', device_time=True)
    assert b.device_time and float(a.u.abs().max()) > 0.
    assert (_deleted(x) > 0) == (name in DELETED) and _deleted(x) == _deleted(y), (_deleted(x), _deleted(y))
    for k in ('u', 'E'):
        assert float((x[k] - y[k]).abs().max()) <= 1e-9 * float(x[k].abs().max()), k


@cuda
@pytest.mark.parametrize('name', SHELLS + FOAMS)
def test_graph_replay_equals_eager_cuda(name):
    r"""Increments replayed from a CUDA graph are bitwise the eager ones, in every state compared.

    One graph is captured and at least ``N - 10`` increments are replayed. Elements are deleted in the
    cases of ``DELETED`` only, so the replay covers deletion."""
    from crashproof.explicit.determinism import set_deterministic
    prev = set_deterministic(True)
    try:
        (_, x), (g, y) = [run(name, 'cuda', device_time=True, cuda_graph=c) for c in (False, True)]
        assert g._graph.captures == 1 and g._graph.replays >= N - 10
        bad = [k for k in x if x[k].numpy().tobytes() != y[k].numpy().tobytes()]
        assert not bad, bad
        assert (_deleted(x) > 0) == (name in DELETED)
    finally:
        set_deterministic(prev)
