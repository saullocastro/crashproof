r"""Energy bookkeeping check of a single-element case of hashin_abaqus.py: material stress work
(trapezoid of the ply stresses) against the shell internal energy and the material dissipation
edis, per increment. Usage from the clone root: pyfex verif/crash/composite_damage/energy_diag.py ft
"""
import sys, numpy as np, torch
sys.path.insert(0, 'verif/crash/composite_damage')
import hashin_abaqus as ha
from crashproof.explicit.composite import LayeredSection, Ply
from crashproof.explicit.model import Amplitude, CrashModel, Prescribed
from crashproof.explicit.shell4 import Shell4
from crashproof.explicit.solver import CrashSolver
torch.set_default_dtype(torch.float64)
case = sys.argv[1] if len(sys.argv) > 1 else 'ft'
D = ha.model_def(case)
mat = ha.material()
sec = LayeredSection([Ply(ha.TPLY, 0., mat, npt=1)])
b = Shell4(D['conn'], ha.TPLY, sec)
orig = b._resultants
acc = dict(wm=0., ie=0., ed=0., n=0, worst=0.)
def wrapped(de, dk, dg, A, dt):
    sig0 = b.sig.clone(); ie0 = float(b.eint.sum()); ed0 = float(b.edis.sum()); hg0 = float(b.ehg.sum()) if hasattr(b,'ehg') else 0.
    out = orig(de, dk, dg, A, dt)
    w = float((b.thk * A * (torch.as_tensor(b.wN)[None, :] * (0.5 * (sig0 + b.sig) * de[:, None, :]).sum(2)).sum(1)).sum())
    acc['wm'] += w; acc['ie'] += float(b.eint.sum()) - ie0; acc['ed'] += float(b.edis.sum()) - ed0
    acc['n'] += 1
    if acc['n'] % 500 == 0:
        print(acc['n'], 'Wmat %.6f  dIE(res) %.6f  edis %.6f  A %.6f' % (acc['wm'], acc['ie'], acc['ed'], float(A[0])), flush=True)
    return out
b._resultants = wrapped
amp = Amplitude('table', t=D['t'], f=D['a'])
pres = [Prescribed(n, d) for n, d in D['fixed']]
for nodes, k, sc in D['moved']:
    sc = np.broadcast_to(np.asarray(sc, float), (len(nodes),))[:, None]
    pres.append(Prescribed(nodes, (k,), 'displacement', sc, amp))
s = CrashSolver(CrashModel(X0=D['X'], rot=np.ones(4, bool), blocks=[b], T=D['T'], prescribed=pres))
while s.t < D['T'] * (1 - 1e-12):
    s.step()
print('end', acc, 'eint', float(b.eint.sum()), 'ehg', float(b.ehg.sum()), s.E)
