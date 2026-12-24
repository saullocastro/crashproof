r"""QA deck of shells, beams and trusses (``miniqa/LOIS/LOI2/BESH/input_44``) against ``ref.extract``.

``python besh.py <BESHV44_0000.rad>``: internal energy at 9.999e-4 s, 1.7380e5 in the reference of the
OpenRadioss QA suite (1.7290e5 here, 2026-12-24)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), *['..'] * 4))
from crashproof.explicit.from_radioss import model_from_radioss, solver_from_radioss  # noqa: E402

m = model_from_radioss(sys.argv[1], strict=False)
s = solver_from_radioss(m)
while s.t < 9.999e-4:
    s.step()
e = [float(b.eint.sum()) for b in m.blocks]
print('t %.5e' % s.t, ' '.join('%s %.5e' % (type(b).__name__, x) for b, x in zip(m.blocks, e)), 'IE %.5e' % sum(e))
