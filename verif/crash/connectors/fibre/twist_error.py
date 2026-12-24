r"""Twist of open sections (I, L; 0.3 rad in 50 mm, elastic-plastic) against Abaqus/Explicit 2023: error against twist.

``python twist_error.py``: end force N, torque T and bending moments M of node 2 of the elements ``ISECTX`` and
``LSECTX`` of ``abqdecks.py``, with the twist strain averaged over the section (``'average'``, as Abaqus) and at each point
(True). The numbers of the Abaqus run are stored in ``ABQ``."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), *['..'] * 4))
T = 2e-3
SECTIONS = {'I': (12., 30., 20., 16., 2., 3., 1.5), 'L': (20., 30., 2., 3.)}
#: time (s): RF1, RM1, RM2, RM3 of node 2 (N, N mm)
ABQ = {'I': {4e-4: (3.071e3, 2.295e4, 3.215e4, -8.434e3), 8e-4: (1.289e4, 5.163e4, 6.759e4, -3.534e4),
             1.2e-3: (2.952e4, 8.983e4, 1.066e5, -8.073e4), 1.6e-3: (3.910e4, 1.306e5, 1.449e5, -9.560e4),
             2e-3: (4.019e4, 1.683e5, 1.791e5, -7.519e4)},
       'L': {4e-4: (3.925e3, 3.005e4, -1.214e4, -4.776e4), 8e-4: (1.648e4, 7.111e4, -4.494e4, -2.020e5),
             1.2e-3: (3.743e4, 1.317e5, -8.841e4, -4.624e5), 1.6e-3: (3.926e4, 1.914e5, -9.075e4, -5.428e5),
             2e-3: (4.033e4, 2.623e5, -9.079e4, -6.329e5)}}


def run(kind, twist_axial, times):
    r"""End force and moments ``(RF1, RM1, RM2, RM3)`` of node 2 at the times"""
    from crashproof.explicit.beam_sections import abaqus_section
    from crashproof.explicit.fibre_beam import FibreBeam
    from crashproof.explicit.model import Amplitude, CrashModel, Prescribed
    from crashproof.explicit.plane_stress import JohnsonCookHardening
    from crashproof.explicit.solver import CrashSolver
    b = FibreBeam([[0, 1]], abaqus_section(kind, SECTIONS[kind]), 210000., 0.3, 7.85e-9, JohnsonCookHardening(300., 500., 0.5),
                  yaxis=[[0., 0., -1.]], shear='elastic', scf=0.25, twist_axial=twist_axial)
    s = CrashSolver(CrashModel(X0=np.array([[0., 0, 0], [50., 0, 0]]), rot=np.ones(2, bool), blocks=[b], T=T, prescribed=[
        Prescribed([0], (0, 1, 2, 3, 4, 5)), Prescribed([1], (0, 1, 2, 4, 5)),
        Prescribed([1], (3,), 'velocity', 0.3 / T, Amplitude('table', [0., 4e-5, 1.], [0., 1., 1.]))]))
    t, h = [], []
    while s.t < T * (1 - 1e-9):
        s.step()
        t.append(s.t)
        h.append([float(s.fint[1, 0])] + s.mint[1].tolist())
    h = np.array(h)
    return np.array([[np.interp(x, t, c) for c in h.T] for x in times])


def errors(kind, twist_axial):
    r"""Rows ``twist angle, error of N, of T, of M`` (relative to the value of Abaqus at the same time; M: vector)"""
    ts = sorted(ABQ[kind])
    a, o = run(kind, twist_axial, ts), np.array([ABQ[kind][t] for t in ts])
    ang = 0.3 * (np.array(ts) - 2e-5) / T
    return np.c_[ang, np.abs(a[:, 0] / o[:, 0] - 1.), np.abs(a[:, 1] / o[:, 1] - 1.),
                 np.linalg.norm(a[:, 2:] - o[:, 2:], axis=1) / np.linalg.norm(o[:, 2:], axis=1)]


if __name__ == '__main__':
    for kind in ABQ:
        for tw in ('average', True):
            print(kind, tw, '\n' + '\n'.join('%6.3f rad  N %7.4f  T %7.4f  M %7.4f' % tuple(r) for r in errors(kind, tw)))
