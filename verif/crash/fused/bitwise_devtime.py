# Device-time mode on the CPU: states of the mixed model (time_mixed.py) after n increments,
# host-time and device-time solver, for a bitwise comparison of two trees (run from the tree):
#     python verif/crash/fused/bitwise_devtime.py out.npz [scale 0.3] [n 120]
import sys, os
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.join(os.getcwd(), 'verif', 'crash', 'fused'))
import numpy as np, torch
import time_mixed as tm
from crashproof.explicit.solver import CrashSolver
from crashproof.explicit.determinism import set_deterministic
set_deterministic(True)
torch.set_default_dtype(torch.float64)
out, sc, n = sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 0.3, int(sys.argv[3]) if len(sys.argv) > 3 else 120
res = {}
for dtm in (False, True):
    m = tm._fuse(tm.mixed_model(sc))
    s = CrashSolver(m, device='cpu', device_time=dtm)
    U = []
    for k in range(n):
        s.step()
        U.append(torch.cat([s.u, s.v, s.w, s.th, s.a]).clone())
    res['dt%d' % dtm] = torch.stack(U).numpy()
    res['E%d' % dtm] = np.array([float(s.E[k]) for k in sorted(s.E)])
    print('device_time', dtm, s.device_time, 'ALLIE %.15e' % float(s.E['ALLIE']), flush=True)
np.savez(out, **res)
