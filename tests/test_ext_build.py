"""The build and cache of the compiled extensions (:mod:`crashproof.ext_build`): what makes a cached
module valid, which units are compiled again after a change, and the lock against a killed builder.
The compiler is not called: ``load`` and the import of the library are replaced.
"""
import json
import os
import re
import shutil
import sys
import threading
import time

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from crashproof import ext_build as eb  # noqa: E402


NSHELL = len(eb.MODULES['shell_cpu'][0])      # compilation units of the compiled shells


@pytest.fixture
def fake(tmp_path, monkeypatch):
    r"""Copy of ``csrc``, its own build directory, and a ``load`` that records the objects it had to
    make"""
    src = tmp_path / 'csrc'
    shutil.copytree(eb.CSRC, src)
    made = []

    def load(name, sources, build_directory, extra_ldflags=(), **kw):
        if extra_ldflags:
            extra_ldflags += ['-ltorch']                  # as torch's load does
        new = []
        for s in sources:
            o = os.path.join(build_directory, os.path.splitext(os.path.basename(s))[0] + '.o')
            if not os.path.exists(o):
                open(o, 'w').close()
                new.append(os.path.basename(s))
        with open(os.path.join(build_directory, name + '.so'), 'a') as f:
            f.write('x')
        made.append(sorted(new))
        return 'built'
    monkeypatch.setattr(eb, 'CSRC', str(src))
    monkeypatch.setattr(eb, 'load', load)
    monkeypatch.setattr(eb, '_import_module_from_library', lambda *a: 'cached')
    monkeypatch.setattr(eb, '_EXT', {})
    monkeypatch.setenv('FEX_BUILD_DIR', str(tmp_path / 'build'))

    def get(key='shell_cpu'):
        eb._EXT.clear()
        return eb.load_ext(key)
    get.src, get.made, get.build = src, made, tmp_path / 'build'
    return get


def test_sources_exist_and_kernels_have_no_torch():
    r"""Every source listed in ``MODULES`` exists, and the kernels include no
    torch or pybind11 header.

    The local includes are followed recursively. The binding files ``*_cpu.cpp`` and ``*_cuda.cpp``
    are exempt."""
    for key, (files, _, _) in eb.MODULES.items():
        for f in files:
            p = os.path.join(eb.CSRC, f)
            assert os.path.exists(p), f
            if not re.search(r'_(cpu|cuda)\.cpp$', f):
                todo, seen = [p], set()
                while todo:
                    q = todo.pop()
                    if q in seen:
                        continue
                    seen.add(q)
                    txt = open(q).read()
                    assert not re.search(r'#\s*include\s*<(torch|ATen|c10|pybind11)', txt), (f, q)
                    todo += [os.path.join(eb.CSRC, i) for i in eb._INC.findall(txt)]


def test_cache_is_used_only_when_nothing_changed(fake, monkeypatch):
    r"""A second load uses the cache; another compiler or a changed library causes a new build."""
    assert fake() == 'built' and len(fake.made[-1]) == NSHELL
    assert fake() == 'cached' and len(fake.made) == 1
    monkeypatch.setenv('CXX', '/other/g++')              # another compiler
    assert fake() == 'built'
    n = len(fake.made)
    with open(fake.build / 'shell_cpu' / 'fex_shell_cpu.so', 'a') as f:      # another library
        f.write('y')
    assert fake() == 'built' and len(fake.made) == n + 1


def test_changed_unit_is_rebuilt_even_with_an_old_date(fake):
    r"""A source with new content but its old date is compiled again, and only that source."""
    fake()
    p = fake.src / 'fex_shell_loops2.cpp'
    st = os.stat(p)
    p.write_text(p.read_text() + '// changed\n')
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns))     # e.g. restored with its old date
    assert fake() == 'built' and fake.made[-1] == ['fex_shell_loops2.cpp']


def test_changed_header_rebuilds_the_units_that_include_it(fake):
    r"""A changed header rebuilds exactly the units that include it, directly or indirectly.

    Three headers are changed: one of all shell units, one of the binding only, and one of another
    module (the cache stays valid)."""
    fake()
    p = fake.src / 'fex_shell.h'                          # indirect include of all units
    p.write_text(p.read_text() + '// changed\n')
    assert fake() == 'built' and len(fake.made[-1]) == NSHELL
    p = fake.src / 'fex_shell_bind.h'                     # the binding only
    p.write_text(p.read_text() + '// changed\n')
    assert fake() == 'built' and fake.made[-1] == ['fex_shell_cpu.cpp']
    p = fake.src / 'fex_contact.h'                        # another module
    p.write_text(p.read_text() + '// changed\n')
    assert fake() == 'cached'


def test_copied_build_directory_is_not_trusted(fake, monkeypatch):
    r"""A copy of the build directory under another path is not taken as a valid cache."""
    fake()
    new = str(fake.build) + '_copy'
    shutil.copytree(fake.build, new)
    monkeypatch.setenv('FEX_BUILD_DIR', new)
    assert fake() == 'built'                              # ninja decides (it knows the paths)


def test_build_directory_without_stamp_is_built_from_scratch(fake):
    r"""Without ``stamp.json`` all units are compiled again, although the objects are there."""
    fake()
    os.remove(fake.build / 'shell_cpu' / 'stamp.json')
    assert fake() == 'built' and len(fake.made[-1]) == NSHELL


def test_variant_sources_follow_csrc(fake):
    r"""The single-precision variant is cached, and both of its units are
    rebuilt when ``fex_core.h`` changes."""
    assert fake('cpu_fp32') == 'built' and fake('cpu_fp32') == 'cached'
    p = fake.src / 'fex_core.h'
    p.write_text(p.read_text() + '// changed\n')
    assert fake('cpu_fp32') == 'built' and len(fake.made[-1]) == 2


def test_variant_sources_are_complete(tmp_path):
    r"""The generated sources of the mixed variant hold every CPU and CUDA unit
    and every local header."""
    from crashproof.fused import _variant_sources
    d = _variant_sources('mixed', str(tmp_path))
    for f in eb.MODULES['cpu'][0] + eb.MODULES['cuda'][0]:
        assert os.path.exists(os.path.join(d, f)), f
    for f in os.listdir(d):                              # every local header is there too
        for i in eb._INC.findall(open(os.path.join(d, f)).read()):
            assert os.path.exists(os.path.join(d, i)), (f, i)


def test_stale_lock_is_taken_over_and_live_lock_is_waited_for(fake, monkeypatch, capsys):
    r"""A lock left by a killed job is taken over; a lock renewed by a live builder is waited for.

    The live builder holds the lock for 2.5 s with a stale time of 1.5 s; the waiting process then
    uses its result and compiles nothing."""
    monkeypatch.setattr(eb, 'STALE', 1.5)
    monkeypatch.setattr(eb, 'BEAT', 0.2)
    d = fake.build / 'shell_cpu'
    d.mkdir(parents=True)
    for f in ('fex_lock', 'lock'):                        # left by a killed job
        (d / f).write_text('')
    assert fake() == 'built' and 'stale lock' in capsys.readouterr().err
    assert not (d / 'fex_lock').exists() and not (d / 'lock').exists()
    # a live builder: the other process waits longer than STALE, then uses its result
    live = eb._Lock(str(d / 'fex_lock'))
    stamp = (d / 'stamp.json').read_text()
    os.remove(d / 'stamp.json')
    assert live.acquire(lambda: False)

    def finish():
        time.sleep(2.5)
        (d / 'stamp.json').write_text(stamp)
        live.release()
    th = threading.Thread(target=finish)
    th.start()
    n = len(fake.made)
    assert fake() == 'cached' and len(fake.made) == n
    th.join()


def test_one_of_several_waiting_processes_takes_over(tmp_path, monkeypatch):
    r"""Twelve threads that find the same stale lock at once hold it one after the other.

    Every thread gets the lock, never two at the same time, and no lock file is left."""
    monkeypatch.setattr(eb, 'STALE', 1.)
    monkeypatch.setattr(eb, 'BEAT', 0.1)
    path = str(tmp_path / 'fex_lock')
    (tmp_path / 'fex_lock').write_text('killed')
    inside, most, order = [], [], []
    start = threading.Barrier(12)                        # all time out at the same moment

    def wait(k):
        lk = eb._Lock(path)
        start.wait()
        assert lk.acquire(lambda: False)
        inside.append(k)
        most.append(len(inside))
        time.sleep(0.1)
        order.append(k)
        inside.remove(k)
        lk.release()
    th = [threading.Thread(target=wait, args=(k,)) for k in range(12)]
    for t in th:
        t.start()
    for t in th:
        t.join(30)
    assert sorted(order) == list(range(12)) and max(most) == 1
    assert os.listdir(tmp_path) == []


def test_take_over_leaves_the_lock_of_a_live_builder(tmp_path):
    r"""A late take-over does not remove the lock of a live builder.

    An abandoned ``.stale`` claim is removed at the second attempt, and releasing a lock that
    belongs to another owner has no effect."""
    live = eb._Lock(str(tmp_path / 'fex_lock'))
    assert live.acquire(lambda: False)
    late = eb._Lock(live.path)
    late._take_over((1, 2, 'killed'))                    # decided before `live` had the lock
    assert late._owner() == live.token and os.listdir(tmp_path) == ['fex_lock']
    os.link(live.path, live.path + '.stale')             # a process killed while it took over
    late._take_over(late._state())
    assert os.path.exists(live.path + '.stale')
    late._take_over(late._state())                       # the claim did not move for STALE: removed
    assert os.listdir(tmp_path) == ['fex_lock']
    late.release()                                       # not its lock
    assert os.path.exists(live.path)
    live.release()
    assert not os.path.exists(live.path)


def test_build_reports_every_failure(fake, monkeypatch, capsys):
    r"""``main`` returns 1 and prints the error of a failed module, and still builds the next one.

    The failed module leaves no lock, and ``MAX_JOBS`` is not left in the environment."""
    ok = eb.load

    def load(name, **kw):
        if 'contact' in name:
            raise RuntimeError('no compiler')
        return ok(name=name, **kw)
    monkeypatch.setattr(eb, 'load', load)
    monkeypatch.delenv('MAX_JOBS', raising=False)
    assert eb.main(['contact_cpu', 'rigid_cpu']) == 1
    assert 'no compiler' in capsys.readouterr().out and 'MAX_JOBS' not in os.environ
    assert json.load(open(fake.build / 'rigid_cpu' / 'stamp.json'))['sig']['units']
    assert not (fake.build / 'contact_cpu' / 'fex_lock').exists()


def test_variant_sources_of_the_package_after_a_test():
    r"""``fused`` keeps no copy of the source path (it may be imported first in a test with ``fake``)"""
    from crashproof import fused
    assert not hasattr(fused, 'CSRC') and fused.ext_build is eb
    assert os.path.dirname(eb.CSRC) == os.path.dirname(os.path.dirname(os.path.abspath(eb.__file__)))


def test_cores(monkeypatch, tmp_path):
    r"""Number of cores for the build: from the affinity, the PBS node file and
    ``SLURM_CPUS_PER_TASK``.

    The lines of this host in the node file count (4) even with ``PBS_NUM_PPN = 1``; a node file
    without this host is ignored; ``SLURM_CPUS_PER_TASK`` is used when it is set."""
    monkeypatch.setattr(os, 'sched_getaffinity', lambda pid: set(range(64)), raising=False)
    for k in ('PBS_NODEFILE', 'SLURM_CPUS_PER_TASK'):
        monkeypatch.delenv(k, raising=False)
    assert eb.cores() == 64
    host = eb.socket.gethostname().split('.')[0]
    nodes = tmp_path / 'nodes'
    nodes.write_text('other\n' * 8 + (host + '\n') * 4)
    monkeypatch.setenv('PBS_NODEFILE', str(nodes))
    monkeypatch.setenv('PBS_NUM_PPN', '1')               # what Torque sets for nodes=<name>:ppn=4
    assert eb.cores() == 4
    nodes.write_text('other\n')                          # not on a node of the job
    assert eb.cores() == 64
    monkeypatch.setenv('SLURM_CPUS_PER_TASK', '2')
    assert eb.cores() == 2


@pytest.mark.parametrize('macros, old', [('#define __GNUC__ 9', True), ('#define __GNUC__ 10', False), ('#define __GNUC__ 4\n#define __clang__ 1', False),
                                         ('', False)])
def test_solids_of_an_old_gcc_with_less_optimization(tmp_path, monkeypatch, macros, old):
    """g++ 9 makes errors in the tetrahedra with -O3: it gets -O2, after -O3, for the solids only"""
    cxx = tmp_path / 'my g++'
    cxx.write_text('#!/bin/sh\ncat << END\n%s\n#define __STDC__ 1\nEND\n' % macros)
    cxx.chmod(0o755)
    monkeypatch.setenv('CXX', "'%s'" % cxx)
    assert ('-O2' in eb._plan('solid_cpu')['extra_cflags']) == old
    assert '-O2' not in eb._plan('shell_cpu')['extra_cflags'] and '-O2' not in str(eb.MODULES)
