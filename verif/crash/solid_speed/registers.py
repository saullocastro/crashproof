r"""Which compiled calls leave the upper halves of the vector registers in use, on any thread

    python registers.py [CASE of cpu_abaqus/decks.py | features:CASE of features.py] ...

Each call of a compiled module is followed by ``xgetbv`` with ECX = 1 on every OpenMP thread: bit 2 of the answer says that an upper half is in use (x86-64 with XINUSE). With them in
use the SSE code that follows runs up to five times slower. A zero counts only if the probe can find the fault: take ``_mm256_zeroupper`` out of ``csrc/fex_solid_v_loops.inc`` and run
"features:C3D10M JC".
"""
import collections
import ctypes
import os
import subprocess
import sys
import tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.dirname(HERE))), os.path.join(os.path.dirname(HERE), 'cpu_abaqus'), HERE]
W = tempfile.mkdtemp(prefix='registers_')
import torch
torch.set_num_threads(4)
so = W + '/libprobe.so'
if not os.path.exists(so):
    open(W + '/probe.c', 'w').write('''#include <omp.h>
static unsigned get(){unsigned a,d; __asm__ volatile("xgetbv":"=a"(a),"=d"(d):"c"(1)); return a;}
void clr(void){
#pragma omp parallel
__asm__ volatile("vzeroupper":::"xmm0");
}
int probe(unsigned*o){int n=0;
#pragma omp parallel
{ o[omp_get_thread_num()]=get();
#pragma omp single
n=omp_get_num_threads();}
return n;}''')
    subprocess.check_call(['gcc', '-O2', '-fno-tree-vectorize', '-mno-avx', '-fopenmp', '-shared', '-fPIC', W + '/probe.c', '-o', so])
P = ctypes.CDLL(so); buf = (ctypes.c_uint * 256)()
hits = collections.OrderedDict()
def wrap(name, f):
    def g(*a, **k):
        P.clr()
        try: return f(*[q._o if type(q) is Proxy else q for q in a], **{i: q._o if type(q) is Proxy else q for i, q in k.items()})
        finally:
            n = P.probe(buf)
            h = hits.setdefault(name, [0, 0, 0, n]); h[0] += 1; h[1] += any(buf[i] & 4 for i in range(n)); h[2] += any(buf[i] & 64 for i in range(n))
    return g
class Proxy:
    def __init__(self, o, name): self.__dict__.update(_o=o, _n=name)
    def __getattr__(self, k):
        v = getattr(self._o, k)
        if callable(v):
            if isinstance(v, type):
                return lambda *a, **kw: Proxy(v(*a, **kw), self._n + '.' + k)
            return wrap(self._n + '.' + k, v)
        return v
    def __setattr__(self, k, v): setattr(self._o, k, v)
    def __call__(self, *a, **k): return self._o(*a, **k)
from crashproof import ext_build
raw = ext_build.load_ext
def load(key):
    m = raw(key)
    return Proxy(m, key)
ext_build.load_ext = load
import crashproof.explicit as ex, importlib, pkgutil
for m in pkgutil.iter_modules(ex.__path__):
    q = importlib.import_module('crashproof.explicit.' + m.name)
    if hasattr(q, 'load_ext'): q.load_ext = load
from crashproof.explicit.solver import CrashSolver
from crashproof.explicit.fused_contact import fuse_contacts
from crashproof.explicit.fused_shell import fuse_model
from crashproof.explicit.fused_tied import fuse_ties
import warnings; warnings.simplefilter('ignore')
print('control: xinuse after clr', end=' '); P.clr(); P.probe(buf); print([buf[i] & 0xe4 for i in range(4)])
for case in sys.argv[1:]:
    hits.clear()
    try:
        if case.startswith('features:'):
            import features; s = CrashSolver(features.model(case[9:], 10))
        else:
            import decks; from crashproof.explicit.from_abaqus import model_from_abaqus
            m = model_from_abaqus(decks.write(W, case, .1)); fuse_model(m); fuse_ties(m); fuse_contacts(m); s = CrashSolver(m)
        for _ in range(30): s.step()
    except Exception as e:
        import traceback; traceback.print_exc(limit=-3)
    print('==', case)
    for k, h in hits.items():
        if h[0] > 5: print('   %-46s calls %4d  ymm upper %4d  zmm upper %4d (%d threads)' % (k, *h))
