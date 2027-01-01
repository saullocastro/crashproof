r"""
=====================================================================
Building the compiled extensions (:mod:`crashproof.ext_build`)
=====================================================================

.. currentmodule:: crashproof.ext_build

All compiled extensions of the package (``csrc/``) are built and loaded here, by
:func:`load_ext`, on first use. To build them beforehand, with all the cores of a job::

    python -m crashproof.ext_build --all      # CPU modules, and CUDA modules if torch has CUDA
    python -m crashproof.ext_build --cpu
    python -m crashproof.ext_build shell_cpu contact_cpu

Every module is a binding (``fex_*_cpu.cpp``, ``fex_*_cuda.cpp``), the only unit that includes torch
headers, and kernel units that do not (``fex_*_loops*.cpp`` on the CPU, ``fex_*_k*.cu`` on CUDA);
``ninja`` compiles the units of a module in parallel.

Environment variables:

``FEX_BUILD_DIR``
    Build directory, default ``~/.cache/crashproof_build``; one subdirectory per module.
``MAX_JOBS``
    Compilations at a time; default the CPUs this process may use (:func:`cores`).
``CXX``
    Host compiler; if unset and ``x86_64-conda-linux-gnu-g++`` is on the ``PATH``, that one.
``TORCH_CUDA_ARCH_LIST``
    Set to ``8.0`` if unset, so that a node without a GPU and an A100 node derive the same flags.
``FEX_NOFMAD``
    If set, the CUDA kernels are compiled with ``-fmad=false``.

Notes
-----
**Cache.** After a build the module's directory gets ``stamp.json``: a hash of the contents of each
unit with every header of ``csrc`` it includes, the flags, the compiler, the torch, Python and CUDA
versions, the absolute path of the directory, and the size and time of the library. When all of it
still holds, the library is loaded without calling ``ninja`` (which looks up the time of every
header, slow on a network file system). Otherwise the objects of the units whose hash changed are
removed (so that a source restored with an old date is rebuilt too) and ``ninja`` decides about the
rest. A directory copied to another path has a stamp of the old path, so ``ninja`` checks it.

**Lock.** One process builds a module, the others wait (``fex_lock``). The builder renews the date
of the lock; a lock whose date stands still for ``STALE`` seconds was left by a killed job and is
taken over. The lock holds a token of its owner, so that of several waiting processes only one takes
over, and a builder that was suspended for longer than ``STALE`` does not remove the lock of its
successor.
"""
import argparse
import functools
import hashlib
import json
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

import torch
from torch.utils.cpp_extension import _import_module_from_library, load

__all__ = ['load_ext', 'build', 'cores', 'MODULES']

CSRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'csrc')
STALE = 600.    # s without a sign of life after which a lock is taken over
BEAT = 20.      # s between the signs of life of a builder
_CCF = ['-DFEX_HAVE_CCF3D']
# module -> (sources, extra flags of all compilers, OpenMP)
# solid_cpu: the vectorizers of g++ -O3 give wrong numbers (NaN) for the tetrahedra of fex_solid_pt_v.h, that for scalar statements (g++ 12.4, AVX2) and that
# for loops (g++ 9.3 to 11.5, AVX-512; tests/test_vector_loops.py). The loops that need vectors are written with them, so both are off (clang knows the flag
# too). g++ 9.3 needs -O2 besides (_old_gcc); -O2 for all would make the solids 15 to 50 % slower
MODULES = {
    'cpu': (['fex_cpu.cpp', 'fex_cpu_loops.cpp'], _CCF, True),
    'cuda': (['fex_cuda.cpp'] + ['fex_cuda_k%s.cu' % k for k in 'ngojcs'], _CCF, False),
    'solid_cpu': (['fex_solid_cpu.cpp', 'fex_solid_loops3d.cpp', 'fex_solid_loops_pt4.cpp', 'fex_solid_loops_pt10.cpp', 'fex_solid_loops_pt11.cpp',
                   'fex_solid_loops_pt6.cpp', 'fex_solid_v_loops.cpp', 'fex_solid_v_loops_avx2.cpp', 'fex_solid_v_loops_avx512.cpp'],
                  ['-ffp-contract=off', '-fno-tree-vectorize'], True),
    'solid_cuda': (['fex_solid_cuda.cpp', 'fex_solid_k3d.cu', 'fex_solid_kpt4.cu', 'fex_solid_kpt10.cu', 'fex_solid_kpt11.cu',
                    'fex_solid_kpt6.cu', 'fex_solid_kfoam.cu'], [], False),
    'shell_cpu': (['fex_shell_cpu.cpp'] + ['fex_shell_loops%d.cpp' % k for k in range(6)]
                  + ['fex_shell_tloops%d.cpp' % k for k in (0, 2, 4, 5)]
                  + ['fex_shell_pts%s.cpp' % k for k in ('', '_avx2', '_avx512')], ['-ffp-contract=off'], True),
    'shell_cuda': (['fex_shell_cuda.cpp'] + ['fex_shell_k%d.cu' % k for k in range(6)]
                   + ['fex_shell_t%d.cu' % k for k in (0, 2, 4, 5)], [], False),
    'shell4fi_cpu': (['fex_shell4fi_cpu.cpp'] + ['fex_shell_fi_loops%s.cpp' % k for k in ('', '_avx2', '_avx512')],
                     ['-ffp-contract=off'], True),
    'shell4fi_cuda': (['fex_shell4fi_cuda.cpp', 'fex_shell_fi_k.cu'], [], False),
    'contact_cpu': (['fex_contact_cpu.cpp', 'fex_contact_loops.cpp', 'fex_contact7_loops.cpp', 'fex_contact_near.cpp', 'fex_contact_search.cpp', 'fex_contact_share.cpp'], [], True),
    'contact_cuda': (['fex_contact_cuda.cpp', 'fex_contact_k.cu', 'fex_contact7_k.cu'], [], False),
    'edge_cpu': (['fex_edge_cpu.cpp', 'fex_edge_loops.cpp', 'fex_edge_near.cpp'], [], True),
    'edge_cuda': (['fex_edge_cuda.cpp', 'fex_edge_k.cu'], [], False),
    'rigid_cpu': (['fex_rigid_cpu.cpp'], [], True),
    'step_cpu': (['fex_step_cpu.cpp'], ['-ffp-contract=off'], True),
    'rigid_cuda': (['fex_rigid_cuda.cpp', 'fex_rigid_k.cu'], [], False),
    'line_cpu': (['fex_line_cpu.cpp', 'fex_line_loops.cpp', 'fex_joint_loops.cpp'], [], True),
    'line_cuda': (['fex_line_cuda.cpp', 'fex_line_k.cu', 'fex_joint_k.cu'], [], False),
}
VARIANTS = ('fp32', 'mixed')     # generated reduced-precision builds of 'cpu' and 'cuda'
_EXT = {}
_INC = re.compile(r'^\s*#\s*include\s*"([^"]+)"', re.M)


def cores():
    r"""Number of CPUs this process may use: the CPU affinity, and not more than the batch job asked
    for: the slots of this host in ``PBS_NODEFILE`` (``PBS_NUM_PPN`` is 1 when the job names its
    node), ``SLURM_CPUS_PER_TASK``"""
    n = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 1)
    v = os.environ.get('SLURM_CPUS_PER_TASK', '')
    if v.isdigit() and int(v) > 0:
        n = min(n, int(v))
    try:
        with open(os.environ.get('PBS_NODEFILE', '')) as f:
            slots = [ln.strip().split('.')[0] for ln in f if ln.strip()]
        n = min(n, slots.count(socket.gethostname().split('.')[0]) or n)
    except OSError:
        pass
    return max(n, 1)


def _build_dir(key):
    root = os.environ.get('FEX_BUILD_DIR', os.path.join(os.path.expanduser('~'), '.cache', 'crashproof_build'))
    return os.path.abspath(os.path.join(root, key))


def _unit_hash(path):
    r"""Hash of the contents of a source and of the local headers it includes, recursively"""
    h, todo, seen = hashlib.sha256(), [path], set()
    while todo:
        p = todo.pop()
        if p in seen or not os.path.exists(p):
            continue
        seen.add(p)
        with open(p, 'rb') as f:
            txt = f.read()
        h.update(os.path.basename(p).encode() + b'\0' + txt + b'\0')
        todo += [os.path.normpath(os.path.join(os.path.dirname(p), i))
                 for i in _INC.findall(txt.decode('utf-8', 'replace'))]
    return h.hexdigest()


@functools.lru_cache(maxsize=None)
def _old_gcc(cxx):
    r"""Is the compiler a g++ before version 10? (``False`` when it does not tell)"""
    try:
        txt = subprocess.run(shlex.split(cxx) + ['-dM', '-E', '-x', 'c++', os.devnull], stdout=subprocess.PIPE,
                             stderr=subprocess.DEVNULL, timeout=60).stdout.decode('utf-8', 'replace')
    except (OSError, ValueError, subprocess.SubprocessError):
        return False
    m = dict(ln.split(None, 2)[1:] for ln in txt.splitlines() if ln.startswith('#define __') and len(ln.split(None, 2)) == 3)
    return '__clang__' not in m and m.get('__GNUC__', '').isdigit() and int(m['__GNUC__']) < 10


def _plan(key):
    r"""Arguments of ``torch.utils.cpp_extension.load`` for a module"""
    base, src, build = key, CSRC, _build_dir(key)
    for v in VARIANTS:
        if key.endswith('_' + v):
            from .fused import _variant_sources
            base = key[:-len(v) - 1]
            src = _variant_sources(v, os.path.join(build, 'src'))
    if 'CXX' not in os.environ:
        gxx = shutil.which('x86_64-conda-linux-gnu-g++')
        if gxx:
            os.environ['CXX'] = gxx
    files, extra, omp = MODULES[base]
    if base == 'solid_cpu' and _old_gcc(os.environ.get('CXX', 'c++')):
        extra = extra + ['-O2']
    kw = dict(name='fex_' + key, sources=[os.path.join(src, f) for f in files],
              extra_cflags=['-O3'] + extra + ['-std=c++17'] + (['-fopenmp'] if omp else []),
              extra_include_paths=[src], build_directory=build, verbose=False)
    if omp:
        kw['extra_ldflags'] = ['-fopenmp']
    if base.endswith('cuda'):
        os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '8.0')
        kw['extra_cuda_cflags'] = ['-O3'] + extra + ['-std=c++17', '-arch=sm_80', '-lineinfo']
        if os.environ.get('FEX_NOFMAD'):
            kw['extra_cuda_cflags'].append('-fmad=false')
    return kw


def _signature(kw):
    cxx = os.environ.get('CXX', 'c++')
    env = {k: os.environ.get(k) for k in ('TORCH_CUDA_ARCH_LIST', 'CUDA_HOME')} if 'extra_cuda_cflags' in kw else {}
    return {'dir': kw['build_directory'], 'cxx': shutil.which(cxx) or cxx, 'python': sys.version,
            'torch': [torch.__version__, torch.version.cuda, os.path.dirname(torch.__file__)], 'env': env,
            # copies: torch's load appends its libraries to the list of linker flags it is given
            'flags': [None if f is None else list(f) for f in
                      (kw['extra_cflags'], kw.get('extra_cuda_cflags'), kw.get('extra_ldflags'))],
            'units': {os.path.basename(s): _unit_hash(s) for s in kw['sources']}}


def _read_stamp(build):
    try:
        with open(os.path.join(build, 'stamp.json')) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _lib_id(path):
    try:
        st = os.stat(path)
        return [st.st_size, st.st_mtime_ns]
    except OSError:
        return None


def _remove(path):
    try:
        os.remove(path)
    except OSError:
        pass


class _Lock:
    r"""Lock file with a sign of life and the token of its owner (module docstring)"""
    def __init__(self, path):
        self.path = path
        self.token = '%s %d %s' % (socket.gethostname(), os.getpid(), uuid.uuid4().hex)
        self._stop, self._thread, self._claim_seen = threading.Event(), None, None

    def _owner(self, path=None):
        try:
            with open(path or self.path) as f:
                return f.read()
        except OSError:
            return None

    def _state(self, path=None):
        r"""What changes when the owner is alive, or is another one"""
        path = path or self.path
        try:
            st = os.stat(path)
        except OSError:
            return None
        return st.st_ino, st.st_mtime_ns, self._owner(path)

    def _take_over(self, state):
        r"""Remove the stale lock seen as ``state``, unless another process does it or did it

        A hard link with a fixed name is the claim: it can be made by one process at a time, and it is
        removed after the lock. If the claim is the lock seen, nobody else can have removed that lock.
        """
        claim = self.path + '.stale'
        try:
            os.link(self.path, claim)
        except FileExistsError:
            old = self._state(claim)              # left by a process killed in the lines below?
            if old == self._claim_seen:
                _remove(claim)
            self._claim_seen = old
            return
        except OSError:
            return
        if self._state(claim) == state:
            print('crashproof: taking over the stale lock %s (%s)' % (self.path, state[2] or 'no owner'),
                  file=sys.stderr, flush=True)
            _remove(os.path.join(os.path.dirname(self.path), 'lock'))     # of torch's load
            _remove(self.path)
        _remove(claim)

    def acquire(self, done):
        r"""Take the lock and return ``True``, or return ``False`` as soon as ``done()``"""
        seen, t0 = None, time.monotonic()
        while True:
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, self.token.encode())
                os.close(fd)
                break
            except FileExistsError:
                pass
            cur = self._state()
            if cur is None:
                continue
            if cur != seen:
                seen, t0 = cur, time.monotonic()
                if done():
                    return False
            elif time.monotonic() - t0 > STALE:
                self._take_over(cur)
                t0 = time.monotonic()
                continue
            time.sleep(0.5)
        self._thread = threading.Thread(target=self._beat, daemon=True)
        self._thread.start()
        return True

    def _beat(self):
        while not self._stop.wait(BEAT):
            try:
                if self._owner() == self.token:
                    os.utime(self.path)
            except OSError:
                pass

    def release(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        if self._owner() == self.token:
            _remove(self.path)


def load_ext(key):
    r"""Compiled extension module, built if its cached build is not current

    Parameters
    ----------
    key : str
        Name in ``MODULES``, or ``cpu_fp32``, ``cpu_mixed``, ``cuda_fp32``, ``cuda_mixed``.

    Returns
    -------
    module
    """
    if key in _EXT:
        return _EXT[key]
    build = _build_dir(key)
    os.makedirs(build, exist_ok=True)
    kw = _plan(key)
    sig = _signature(kw)
    lib = os.path.join(build, kw['name'] + '.so')

    def current():
        s = _read_stamp(build)
        return s.get('sig') == sig and s.get('lib') is not None and s['lib'] == _lib_id(lib)

    if not current():
        lock = _Lock(os.path.join(build, 'fex_lock'))
        if lock.acquire(current):
            try:
                if not current():
                    _EXT[key] = _compile(kw, sig, lib)
            finally:
                lock.release()
    if key not in _EXT:
        _EXT[key] = _import_module_from_library(kw['name'], build, True)
    return _EXT[key]


def _compile(kw, sig, lib):
    build = kw['build_directory']
    old = _read_stamp(build).get('sig', {}).get('units', {})
    stamp = os.path.join(build, 'stamp.json')
    # objects of changed units; without a stamp nothing is known about the objects: remove all
    for s in kw['sources']:
        f = os.path.basename(s)
        if old.get(f) != sig['units'][f]:
            stem = os.path.join(build, os.path.splitext(f)[0])
            for o in (stem + '.o', stem + '.cuda.o'):
                if os.path.exists(o):
                    os.remove(o)
    if os.path.exists(stamp):
        os.remove(stamp)
    jobs = os.environ.get('MAX_JOBS')
    if jobs is None:
        os.environ['MAX_JOBS'] = str(cores())
    try:
        mod = load(**kw)
    finally:
        if jobs is None:
            os.environ.pop('MAX_JOBS', None)
    tmp = '%s.%d' % (stamp, os.getpid())
    with open(tmp, 'w') as f:
        json.dump({'sig': sig, 'lib': _lib_id(lib)}, f, indent=1)
    os.replace(tmp, stamp)
    return mod


def build(keys, verbose=True):
    r"""Build several modules at a time

    Parameters
    ----------
    keys : list of str
        Modules, see :func:`load_ext`.
    verbose : bool, optional
        Print the time of each module. Default ``True``.

    Returns
    -------
    dict
        Exception of each module that failed (empty: all built).

    Notes
    -----
    Twice as many modules at a time as :func:`cores`, with two compilations each: on a network
    file system the compilers wait for headers most of the time. With ``MAX_JOBS`` set, that many
    modules with ``MAX_JOBS`` compilations each.
    """
    failed = {}
    had = os.environ.get('MAX_JOBS')
    n = int(had) if had and had.isdigit() else 2 * cores()
    if had is None:
        os.environ['MAX_JOBS'] = '2'

    def one(k):
        t = time.time()
        try:
            load_ext(k)
            msg = 'built or current'
        except Exception as e:   # report every module, not only the first that fails
            failed[k] = e
            msg = 'FAILED: %s' % e
        if verbose:
            print('%-14s %7.1f s  %s' % (k, time.time() - t, msg), flush=True)
    try:
        with ThreadPoolExecutor(max(1, min(n, len(keys)))) as ex:
            list(ex.map(one, keys))
    finally:
        if had is None:
            os.environ.pop('MAX_JOBS', None)
    return failed


def main(argv=None):
    r"""Command line of ``python -m crashproof.ext_build``

    Parameters
    ----------
    argv : list of str, optional
        Arguments. Default ``None``: those of the process.
    """
    cpu = ['solid_cpu', 'shell_cpu', 'shell4fi_cpu', 'contact_cpu', 'edge_cpu', 'cpu', 'cpu_fp32', 'cpu_mixed', 'rigid_cpu', 'line_cpu', 'step_cpu']
    cuda = ['cuda', 'cuda_fp32', 'cuda_mixed', 'shell_cuda', 'shell4fi_cuda', 'solid_cuda', 'contact_cuda', 'edge_cuda', 'rigid_cuda',
            'line_cuda']
    ap = argparse.ArgumentParser(prog='python -m crashproof.ext_build',
                                 description='Build the compiled extensions of crashproof into $FEX_BUILD_DIR.')
    ap.add_argument('modules', nargs='*', metavar='module', help='one of: ' + ' '.join(cpu + cuda))
    ap.add_argument('--cpu', action='store_true', help='all CPU modules')
    ap.add_argument('--cuda', action='store_true', help='all CUDA modules')
    ap.add_argument('--all', action='store_true', help='all CPU modules, and the CUDA modules if torch has CUDA')
    a = ap.parse_args(argv)
    keys = list(a.modules)
    if a.cpu or a.all:
        keys += cpu
    if a.cuda or (a.all and torch.version.cuda is not None):
        keys += cuda
    keys = list(dict.fromkeys(keys))
    bad = [k for k in keys if k not in cpu + cuda]
    if bad or not keys:
        ap.error('unknown module: %s' % ' '.join(bad) if bad else 'nothing to build (try --all)')
    t = time.time()
    failed = build(keys)
    print('%d of %d modules in %.1f s on %d cores' % (len(keys) - len(failed), len(keys), time.time() - t, cores()))
    return 1 if failed else 0


if __name__ == '__main__':
    # the module under its own name, so that the cache of loaded modules is the one of the package
    from crashproof.ext_build import main as _main
    sys.exit(_main())
