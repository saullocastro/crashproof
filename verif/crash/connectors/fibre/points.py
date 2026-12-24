r"""Integration points and inertias printed by the OpenRadioss starter for ``ELX`` against ``radioss_section``"""
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, *['..'] * 4)]
from crashproof.explicit.beam_sections import radioss_section  # noqa: E402
from ordecks import SECT  # noqa: E402

o = open(os.path.join(sys.argv[1], 'ELX', 'ELX_0000.out')).read().split('INTEGRATED BEAM PROPERTY SET')[1:]
num = lambda key, t: [float(x) for x in re.findall(key + r'[ .]*=\s*(\S+)', t)]
for s, t in zip(SECT, o):
    P = np.c_[num('LOCAL Y POSITION', t), num('LOCAL Z POSITION', t), num('POINT AREA', t)]
    I = [num('MOMENT OF INERTIA I' + k, t)[0] for k in ('YY', 'ZZ', 'XX')]
    if s[0] == 21:
        print(s, 'refused; %d points' % len(P), P[:3])
        continue
    S = radioss_section(*s)
    Q = np.c_[S.y, S.z, S.A]
    d = max(np.abs(Q - p).max(1).min() for p in P) if len(P) == len(Q) else -1.
    mine = [S.A @ (S.z ** 2 + S.A / 12), S.A @ (S.y ** 2 + S.A / 12)]
    print('%2d %2d  points %3d %3d  largest distance %.1e  Iyy, Izz printed/ours %.5f %.5f' % (
        s[0], s[1], len(P), len(Q), d, I[0] / mine[0], I[1] / mine[1]))
    if not 0 <= d < 1e-5 and '-v' in sys.argv:
        print(P[:30])
