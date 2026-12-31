r"""Indices of the points of large blocks of layered shells

With 32 points of 27 states the states of element 2 485 513 reach beyond 2^31 numbers, those of the element before do not. ``csrc/test/shell_index_host.cpp`` runs the point loop of
``csrc/fex_shell.h``, which the CPU and CUDA share, for one element; memory exists only at the
entries of that element."""
import os
import shutil
import subprocess
import sys

import pytest

CSRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'csrc', 'test')
RUN = '''import ctypes, sys
out = (ctypes.c_double * 67)()
if ctypes.CDLL(sys.argv[1]).layered_element(int(sys.argv[2]), out):
    sys.exit(77)
print(*[repr(x) for x in out])'''


@pytest.fixture(scope='module')
def lib(tmp_path_factory):
    cxx = os.environ.get('CXX') or shutil.which('x86_64-conda-linux-gnu-g++') or shutil.which('c++')      # as crashproof/ext_build.py
    old = cxx is None or subprocess.run([cxx, '-std=c++17', '-E', '-x', 'c++', os.devnull], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode
    if old or not sys.platform.startswith('linux'):
        pytest.skip('needs a compiler for C++17 and Linux')
    so = str(tmp_path_factory.mktemp('index') / 'libshell_index.so')
    cmd = [cxx, '-O1', '-std=c++17', '-shared', '-fPIC', '-o', so, os.path.join(CSRC, 'shell_index_host.cpp')]
    subprocess.run(cmd, check=True)
    return so


def _element(lib, e):
    r"""Forces, strains and stresses of element ``e``; in a process of its own, as a wrong index ends it"""
    p = subprocess.run([sys.executable, '-c', RUN, lib, str(e)], stdout=subprocess.PIPE)
    if p.returncode == 77:
        pytest.skip('no address space')
    assert p.returncode == 0, 'element %d: process ended with %d' % (e, p.returncode)
    return [float(x) for x in p.stdout.split()]


@pytest.mark.parametrize('e', [2485512, 2485513, 20000000])
def test_element_with_a_high_number(lib, e):
    a, b = _element(lib, 0), _element(lib, e)
    assert a[0] > 0.1 and all(x == 1e-3 for x in a[3::2])
    assert a == b
