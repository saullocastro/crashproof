"""The C++ port of ccf3d (``csrc/ccf3d.cuh``, the material of the fused increment) against the
Fortran VUMAT ``scripts/umat/ccf3d_vumat.f`` of the project.

The header is compiled for the host with g++ through the harness ``csrc/test/ccf3d_host.cpp``
(``-O2``, no FMA contraction on x86-64, so the Fortran rounding is kept) and loaded with
ctypes. Skipped without g++ or without the stored gfortran replays
(``runs/sfea_verif/ccf3d/v1_paths``).
"""
import os
import ctypes
import shutil
import subprocess

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V1DIR = os.path.expanduser('~/2026_paper_Humberto_graph_NN/runs/sfea_verif/ccf3d/v1_paths')


@pytest.fixture(scope='module')
def lib(tmp_path_factory):
    if shutil.which('g++') is None:
        pytest.skip('no g++')
    so = str(tmp_path_factory.mktemp('cuh') / 'libccf3d_host.so')
    subprocess.run(['g++', '-O2', '-std=c++11', '-shared', '-fPIC', '-o', so,
                    os.path.join(ROOT, 'csrc', 'test', 'ccf3d_host.cpp')], check=True)
    return ctypes.CDLL(so)


def dp(a):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


@pytest.mark.parametrize('case', ['X_random_0', 'CCFD_random_1', 'mode2-_l0.2'])
def test_onestep_vs_fortran(lib, case):
    r"""One increment of the C++ port from the stored Fortran state, for every step of three paths.

    The paths are a random multiaxial one, a random multiaxial one with the coupon properties, and
    transverse compression (mode 2-) with l = 0.2 mm. The stress equals the gfortran output to 1e-13
    of the largest stress (measured: bit-identical), the 24 ccfcore SDVs to 1e-13 of each SDV's
    range."""
    d = os.path.join(V1DIR, 'replay_' + case)
    if not os.path.isfile(os.path.join(d, 'out.txt')):
        pytest.skip('Fortran replay output not available')
    lines = open(os.path.join(d, 'props.txt')).read().split('\n')
    props = np.array([float(v) for v in lines[1].split()])
    P = np.loadtxt(os.path.join(d, 'path.txt')).reshape(-1, 6)
    n = len(P)
    out = np.loadtxt(os.path.join(d, 'out.txt')).reshape(n, 66)
    sF, svF = out[:, :6], out[:, 6:30]
    e0 = np.ascontiguousarray(np.vstack([np.zeros(6), P[:-1]]))
    de = np.ascontiguousarray(P - e0)
    s0 = np.ascontiguousarray(np.vstack([np.zeros(6), sF[:-1]]))
    sv = np.ascontiguousarray(np.vstack([np.zeros(24), svF[:-1]]))
    s1 = np.zeros((n, 6))
    cl = np.full(n, float(lines[2]))
    lib.core_batch(dp(props), ctypes.c_int(n), dp(e0), dp(de), dp(s0), dp(sv),
                   ctypes.c_double(1.0), dp(cl), dp(s1))
    assert np.abs(s1 - sF).max() <= 1e-13*max(1.0, np.abs(sF).max())
    rng = np.maximum(np.abs(svF).max(axis=0), 1e-300)
    assert (np.abs(sv - svF)/rng).max() <= 1e-13
