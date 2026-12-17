r"""Drilling rotations of the QEPH shell: the numerical examples of Zhu and Zacharia (1996) and the
drilling benchmarks of structfea (``tests/test_drilling_benchmarks.py``, C1 to C4) that
:mod:`drill_bench` lacks, run with OpenRadioss (QEPH, ``Idrill`` 0 and 1) and :class:`ShellQEPH`.

Same scheme as :mod:`drill_bench` (whose runners and case format this module extends): quasi-static
problems with a smooth load ramp over ``Tr`` (5 periods `T_1` of the lowest mode, 10 for the large
rotation cases), a hold to ``T``, mass-proportional damping `\alpha = 2\pi/T_1`; linear cases at
the load factor ``F = 1e-3`` (result divided by ``F``), large-rotation cases at the full load
(``F = 1``). Dynamic cases (``dyn``) are undamped. Extensions of the case dict: loads on dofs 3-5
(moments), ``presc`` (prescribed displacements/rotations with the smooth ramp), ``v0`` (initial
velocities), ``metric`` (function of the displacement histories), ``mat['jc']`` (J2 plasticity,
``/MAT/PLAS_JOHNS`` and :class:`J2JohnsonCookPlaneStress`).

References: ZZ = Zhu, Y. and Zacharia, T. (1996), CMAME 136, 165-203, Sec. 7; MH = MacNeal and
Harder (1985), FEAD 1, 3-20, Table 3; ITW = Ibrahimbegovic, Taylor, Wilson (1990), IJNME 30, Tables
II-III; A84 = Allman (1984), C&S 19, Table 3. ``sf pen``/``sf enr``: structfea ``Quad4`` (implicit,
linear, MITC4 shear) with ``drilling_model`` 1 (penalty, K6ROT 100) and 0 (Allman-type enriched),
from the docstrings of ``tests/test_drilling_benchmarks.py`` and rerun here (distorted mesh).

Cases (all new; geometry and loads in :func:`_cases`):

- ``zz_patch1``: one-element uniform tension (ZZ Sec. 7.1, Fig. 5): skewed element (0,0), (6,0),
  (10,4), (0,4), E = 1000, nu = 0.3, t = 1, unit forces along x at the two right nodes, minimum
  in-plane supports, rotations free; exact `u_x = 2F x/(E h t)` at (10, 4): 5e-3.
- ``zz_kplate``: Kirchhoff plate bending patch test (ZZ Sec. 7.1, Fig. 6, Table 2): w and the
  rotations of the analytical field `w = 0.09 + 0.025x + 0.03y + 0.001x^2 + 0.002xy + 0.0015y^2`
  (fitted to Table 2 exactly; `\theta_x = w_{,y}`, `\theta_y = -w_{,x}`) prescribed at the corners,
  t = 0.1, E = 1e6, nu = 0.25 (not given in ZZ); value: max over the inner nodes 5-8 of w/w_exact
  (w only; OpenRadioss has no rotation output). ZZ 'Present': w exact at all four nodes.
- ``zz_rollup_q``, ``_h``, ``_f``: roll-up of a clamped beam (ZZ Sec. 7.2, Fig. 7): L = 12, b = t
  = 1, E = 30e6, nu = 0, 12 x 1 mesh (ZZ does not give it), end moment `M = M_0/4` (quarter
  circle), `M_0/2` (half) and `M_0 = 2\pi EI/L` (full circle), large rotation; exact 1/r = M/EI:
  tip uz = 7.639 (q), tip ux = -12 (h, with uz = 7.639; f, tip back at the root).
- ``zz_ipd_lin``, ``zz_ipd_q``: in-plane bending by drilling moments (ZZ Sec. 7.3, Fig. 8): same
  beam in the x-y plane, 24 x 2 (ZZ: 2 x 24), drilling moment Mz at the 3 tip nodes (1/4, 1/2,
  1/4); lin: tip uy per unit moment, beam theory `ML^2/2EI` = 2.88e-5; q: `M_0/4`, tip uy of
  the centre node 7.639 (beam theory; ZZ notes a local disturbance from the inconsistent load).
- ``zz_tors_90``, ``zz_tors_180``: torsion of a flat strip (ZZ Sec. 7.4, Fig. 9): L = 1, w = 0.25,
  t = 0.1, E = 6.825e7, nu = 0.3, 10 x 2, torque 3050 / 6050 at the tip (nodal moments Mx
  1/4, 1/2, 1/4); ZZ: "about 90 degrees" / 180 degrees. Value: tip twist angle (deg).
- ``zz_tc_4x1``, ``_8x2``, ``_16x4``, ``_dist``: thick cantilever with tip shear (ZZ Sec. 7.5, Fig.
  10, Table 3) = Allman's cantilever (structfea C4): L = 48, h = 12, t = 1, E = 30000, nu = 0.25,
  P = 40 as the parabolic traction, root clamped (u, v, drilling), membrane (w, rx, ry fixed);
  tip v at y = 0. Exact 0.3553 (ZZ Table 3; A84 Table 3: 0.3558). ZZ 'Present': 0.3284,
  0.3504, 0.3552, 0.3583; ITW [41]: 0.3445, 0.3504, 0.3543, 0.3066 (dist).
- ``zz_tb_fy_48``, ``zz_tb_fz_48``: twisted beam 48 x 8 (ZZ Sec. 7.6, Table 4). ZZ 'Present'
  (x1e-3): 12 x 2: 5.397 / 1.727 (existing ``tb_fy``/``tb_fz`` of :mod:`drill_bench`), 48 x 8:
  5.416 / 1.751; exact 5.424 / 1.754. ZZ Table 5 (12 x 2, drilling factor k = 0.01, 0.1, 1, 10):
  in-plane 5.435, 5.404, 5.397, 5.394, out-of-plane 1.800, 1.737, 1.727, 1.724; without drilling
  dof 226.8 / 171.5.
- ``zz_tb_dyn``: twisted beam 12 x 2, in-plane tip load constant in time from t = 0, undamped
  (ZZ Sec. 7.6, Fig. 12); value: peak tip displacement, ZZ 0.010848 (twice the static).
- ``zz_hemi_lin``, ``zz_hemi_nl``: pinched hemisphere with 18 degree hole (ZZ Sec. 7.7, Figs.
  13-14): R = 10, t = 0.04, E = 6.825e7, nu = 0.3, quarter, 16 x 16, inward force at A (R,0,0),
  outward at B (0,R,0) on the quarter model. lin: unit loads, mean |u| at A and B, MH 0.094
  (quarter with F = 1). nl: F = 400 on the quarter (convention assumed), ZZ Fig. 14 read from
  the graph: about 4.1 (x, A) and 8.1 (y, B); value |u_A|, second value |u_B|.
- ``zz_cyl``: cylindrical panel loaded impulsively (ZZ Sec. 7.8, Figs. 15-16; Morino et al.):
  R = 2.94 in, L = 12.56, h = 0.125, 120 degrees, rho = 2.5e-4, E = 10.5e6, nu = 0.33,
  elastic-perfectly plastic sigma_y = 44000 (psi), v0 = 5650 in/s inward over |psi| <= 30 deg and
  the central 10.205 in, half model 16 x 32 (crown symmetry), straight edges clamped, ends
  simply supported; crown deflection at Y = 6.28 and 9.42: ZZ Fig. 16 (read from the graph)
  peak about 1.2-1.3 (explicit/implicit) and 0.62-0.7. Value: peak at 6.28; second: at 9.42.
- ``c1_cook_<n>`` (n = 1..16): Cook's membrane, v at (48, 52) (structfea C1). Reference 23.91
  (ITW Sec. 4.4; Felippa 2003: 23.956); ITW Table III D-type: 14.065, 20.682, 22.984, 23.626.
- ``c2_ext_<mesh>``: MH straight cantilever 6 x 1, unit tip extension, MH 3.0e-5.
- ``c2_twist_<ny>``: MH straight cantilever, 6 x ny regular, unit tip torque as a couple of z
  forces on the extreme tip nodes; twist `(u_z^{top} - u_z^{bot})/w`, MH 0.03208.
- ``c3_ip_<ny>``, ``c3_oop_<ny>``: MH curved beam (90 deg, r 4.12-4.32, t = 0.1, E = 1e7, nu =
  0.25), 6 x ny, unit tip load in-plane (MH 0.08734) / out-of-plane (MH 0.5022).

Dropped: ZZ Sec. 7.9 (deep drawing of a square cup, Numisheet'93: rigid tools, friction, Hill'48)
and Sec. 7.10 (composite tube impact with the damage model of Botkin et al.; data not in ZZ).
Every other example is run (no example needs an implicit-only solution).

Results (displacement per unit load unless stated; OR0/OR1: OpenRadioss latest-20260615 QEPH
``Idrill`` 0/1; ``Q``: ShellQEPH default; ``Q+pen``: ``drilling = 1``; ``Zhu``: drilling_model='zhu', drill_coupling='radioss';
``KE/IE``: kinetic (incl. rotational) over internal energy at the end). Filled from
``RUNS/{or,ours}_results.jsonl`` (``python drill_zhu_cases.py table`` prints the raw table)::

    case          ref       OR0       OR1       Q         Q+pen     Zhu       KE/IE OR1,pen  
    zz_patch1     0.005     0.004998  0.004993  0.004998  0.004997  0.004993  2e-07,4e-08
    zz_kplate     1         1         1         1         1         1         2e-10,5e-10
    zz_rollup_q   7.639     0.5       7.645     7.646     7.645     7.645     9e-17,4e-17
    zz_rollup_h   -12       0.5       -12.13    n.s.      -12       -13.2     5e-04,3e-29
    zz_rollup_f   -12       0.5       0.5       n.s.      n.s.      n.s.      2e+00,nan
    zz_ipd_lin    2.88e-05  0         2.883e-05 0         2.715e-05 2.883e-05 3e-15,6e-15
    zz_ipd_q      7.639     0         7.653     0         7.392     7.653     3e-17,2e-20
    zz_tors_90    90        93.51     89.38     93.52     89.28     89.4      7e-18,5e-17
    zz_tors_180   180       177.6     173.3     177.6     172.2     173.3     4e-16,5e-16
    zz_tc_4x1     0.3553    0.3283    0.3283    0.3283    0.3246    0.3283    8e-15,3e-15
    zz_tc_8x2     0.3553    0.3462    0.3462    0.3462    0.3426    0.3462    8e-16,1e-16
    zz_tc_16x4    0.3553    0.3531    0.3531    0.3531    0.3508    0.3531    1e-15,9e-20
    zz_tc_dist    0.3553    0.2906    0.3266    0.2906    0.2876    0.3266    1e-14,6e-15
    zz_tb_fy_48   0.005424  0.005416  0.005413  0.005416  0.005414  0.005415  2e-14,2e-14
    zz_tb_fz_48   0.001754  0.00175   0.001749  0.00175   0.001746  0.00175   6e-15,6e-15
    zz_tb_dyn     0.01085   0.01072   0.01071   0.01072   0.01076   0.01072   5e-04,2e-03
    zz_hemi_lin   0.094     0.09315   0.09305   0.09315   0.09303   0.09305   1e-17,1e-17
    zz_hemi_nl    4.1       9.749     9.674     9.749     9.739     9.719     3e-23,2e-22
    zz_cyl        1.2       1.331     1.329     1.323     1.321     1.321     4e-03,4e-03
    c1_cook_1     23.91     7.495     9.678     7.495     7.489     9.678     8e-14,3e-06
    c1_cook_2     23.91     14.43     19.08     14.43     14.4      19.08     7e-14,7e-15
    c1_cook_4     23.91     20.24     22.54     20.24     20.16     22.54     4e-14,9e-15
    c1_cook_8     23.91     22.83     23.55     22.83     22.74     23.55     3e-14,2e-14
    c1_cook_16    23.91     23.64     23.84     23.64     23.59     23.84     3e-14,2e-14
    c2_ext_rect   3e-05     2.986e-05 2.986e-05 2.986e-05 2.986e-05 2.986e-05 4e-15,3e-15
    c2_ext_trap   3e-05     2.988e-05 2.993e-05 2.988e-05 2.988e-05 2.993e-05 1e-05,4e-06
    c2_ext_para   3e-05     2.988e-05 2.996e-05 2.988e-05 2.988e-05 2.996e-05 1e-06,3e-06
    c2_twist_1    0.03208   0.03036   0.03018   0.03036   0.03036   0.03018   6e-11,1e-10
    c2_twist_2    0.03208   0.03192   0.03171   0.03193   0.03193   0.03172   1e-20,5e-22
    c2_twist_4    0.03208   0.03275   0.03252   0.03275   0.03275   0.03252   5e-18,3e-16
    c3_ip_1       0.08734   0.0728    0.0725    0.0728    0.02833   0.0725    1e-15,4e-16
    c3_oop_1      0.5022    0.4769    0.4734    0.4769    0.4768    0.4734    1e-16,3e-17
    c3_ip_2       0.08734   0.07586   0.07557   0.07586   0.02176   0.07557   5e-15,1e-16
    c3_oop_2      0.5022    0.4769    0.4734    0.4769    0.4768    0.4734    9e-17,2e-17
    c3_ip_4       0.08734   0.07668   0.07642   0.07668   0.01744   0.07642   6e-15,2e-17
    c3_oop_4      0.5022    0.4865    0.4821    0.4865    0.4863    0.4821    5e-16,3e-16

``Zhu``: ShellQEPH ``drilling_model=zhu, drill_coupling=radioss`` (compiled block); equal to OR1
to 4-5 digits except zz_rollup_h (OR1 not settled) and the twisted beam (warped, 5e-4).

Usage::

    python drill_zhu_cases.py or   [names]              # OpenRadioss Idrill 0 and 1 -> RUNS/<name>_d<i>
    python drill_zhu_cases.py ours [names] [kw=value]   # ShellQEPH with block keywords, e.g.
    python drill_zhu_cases.py ours zz_ipd_lin c1_cook_2 drilling_model=zhu
    python drill_zhu_cases.py list                      # names and references

``RUNS`` (OpenRadioss run directories and the result files) is ``$DRILL_ZHU_RUNS``, default
``~/2026_paper_Humberto_graph_NN/runs/fextorch_verif/drill/or_runs/zhu_cases``.
"""
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))

import drill_bench as DB  # noqa: E402
from radrun import write_deck, run  # noqa: E402

RUNS = os.environ.get('DRILL_ZHU_RUNS', os.path.expanduser(
    '~/2026_paper_Humberto_graph_NN/runs/fextorch_verif/drill/or_runs/zhu_cases'))
DIRS = ['X', 'Y', 'Z', 'XX', 'YY', 'ZZ']


def mh_grade(value, ref):
    r"""Grade of MacNeal and Harder (1985), p. 14: A <= 2 %, B <= 10 %, C <= 20 %, D <= 50 %, F"""
    e = abs(value / ref - 1.)
    for g, lim in zip('ABCD', (0.02, 0.10, 0.20, 0.50)):
        if e <= lim:
            return g
    return 'F'


# ------------------------------------------------------------------------------- geometry
def grid(P, nx, ny):
    r"""Structured mesh of the map ``P(s, r)`` (s, r in [0, 1]): node ``j*(nx+1)+i``"""
    X = np.array([P(i / nx, j / ny) for j in range(ny + 1) for i in range(nx + 1)], float)
    m = nx + 1
    conn = [[j * m + i, j * m + i + 1, (j + 1) * m + i + 1, (j + 1) * m + i]
            for j in range(ny) for i in range(nx)]
    return X, np.array(conn)


def merge_bcs(nn, items):
    r"""Combine (code, nodes) items into one code per node; returns drill_bench ``bcs``"""
    code = np.zeros((nn, 6), bool)
    for c, nodes in items:
        b = np.array([ch == '1' for ch in c.replace(' ', '')])
        for n in nodes:
            code[n] |= b
    out = {}
    for n in range(nn):
        if code[n].any():
            s = ''.join('1' if x else '0' for x in code[n])
            out.setdefault(s[:3] + ' ' + s[3:], []).append(n)
    return list(out.items())


def parabolic_tip(y, nodes, W, H, t=1.):
    r"""Consistent nodal y-forces of the parabolic shear `\tau = 3W/(2Ht)(1 - 4y^2/H^2)` on the
    tip edge (nodes sorted by y), 3-point Gauss per segment (exact)"""
    f = np.zeros(len(nodes))
    g, w = np.polynomial.legendre.leggauss(3)
    for k in range(len(nodes) - 1):
        ya, yb = y[nodes[k]], y[nodes[k + 1]]
        for xi, wq in zip(g, w):
            S1, S2 = 0.5 * (1 - xi), 0.5 * (1 + xi)
            yq = S1 * ya + S2 * yb
            tau = 3. * W / (2. * H * t) * (1. - 4. * (yq / H) ** 2)
            f[k] += wq * (yb - ya) / 2. * S1 * tau * t
            f[k + 1] += wq * (yb - ya) / 2. * S2 * tau * t
    return f


def _dyn(T1, F=1e-3, slow=False):
    k = 10. if slow else 5.
    return dict(Tr=k * T1, T=(k + 3.) * T1, alpha=2. * math.pi / T1, F=F)


def _mean(nodes, dof, sign=1.):
    return lambda t, U, c: dict(u=sign * float(np.mean(U[-1, nodes, dof])) / c['F'])


def _cases():
    C = {}
    # ---------------------------------------------------------- ZZ 7.1 one-element patch test
    X = np.array([[0., 0, 0], [6., 0, 0], [10., 4, 0], [0., 4, 0]])
    C['zz_patch1'] = dict(X=X, conn=np.array([[0, 1, 2, 3]]), t=1., mat=dict(E=1000., nu=0.3, rho=1.),
                          bcs=merge_bcs(4, [('111 000', [0]), ('101 000', [3]), ('001 000', [1, 2])]),
                          loads=[(1, 0, 1.), (2, 0, 1.)], out=([2], 0), ref=2. * 10. / (1000. * 4.),
                          src='ZZ Fig.5 (exact)', **_dyn(1.5))
    # ---------------------------------------------------------- ZZ 7.1 Kirchhoff plate patch test
    X = np.array([[0, 10, 0], [0, 0, 0], [10, 0, 0], [10, 10, 0], [2, 2, 0], [8, 3, 0], [8, 7, 0],
                  [4, 7, 0]], float)
    conn = np.array([[1, 2, 5, 4], [2, 3, 6, 5], [3, 0, 7, 6], [0, 1, 4, 7], [4, 5, 6, 7]])
    w = lambda x, y: 0.09 + 0.025 * x + 0.03 * y + 0.001 * x * x + 0.002 * x * y + 0.0015 * y * y
    thx = lambda x, y: 0.03 + 0.002 * x + 0.003 * y
    thy = lambda x, y: -(0.025 + 0.002 * x + 0.002 * y)
    bnd = [0, 1, 2, 3]
    presc = [([n], (2, 3, 4), [w(*X[n, :2]), thx(*X[n, :2]), thy(*X[n, :2])]) for n in bnd]
    wex = np.array([w(*X[n, :2]) for n in range(8)])

    def kp(t, U, c):
        r = U[-1, 4:8, 2] / c['F'] / wex[4:8]
        return dict(u=float(r[np.argmax(abs(r - 1))]), w5=float(r[0]), w6=float(r[1]), w7=float(r[2]),
                    w8=float(r[3]))
    C['zz_kplate'] = dict(X=X, conn=conn, t=0.1, mat=dict(E=1e6, nu=0.25, rho=1.),
                          bcs=[('110 001', bnd)], loads=[], presc=presc, out=(list(range(8)), 2),
                          metric=kp, ref=1.0, src='ZZ Table 2 (w/w_exact)', **_dyn(0.6))
    # ---------------------------------------------------------- ZZ 7.2 roll-up, 7.3 in-plane bending
    L, EI = 12., 30e6 / 12.
    M0 = 2. * math.pi * EI / L
    Xb, cb = grid(lambda s, r: (L * s, r - 0.5, 0.), 24, 2)
    root = [j * 25 for j in range(3)]
    tip = [j * 25 + 24 for j in range(3)]
    mat = dict(E=30e6, nu=0., rho=1.)
    wts = [0.25, 0.5, 0.25]
    r = L / (math.pi / 2)

    # roll-up on 12 x 1 (element edge = t; the 24 x 2 mesh, edge 0.5 < t, blows up near 80 deg of
    # tip rotation in OpenRadioss even with the time step scale 0.3)
    X1, c1 = grid(lambda s, r: (L * s, r - 0.5, 0.), 12, 1)
    tip1, root1 = [12, 25], [0, 13]

    def ru(key, tip=tip1):
        return lambda t, U, c: dict(u=float(np.mean(U[-1, tip, key[0]])) / c['F'],
                                    v=float(np.mean(U[-1, tip, key[1]])) / c['F'])
    for sfx, frac, ref in (('q', 0.25, r), ('h', 0.5, -L), ('f', 1., -L)):
        C['zz_rollup_' + sfx] = dict(
            X=X1, conn=c1, t=1., mat=mat, bcs=[('111 111', root1)],
            loads=[(n, 4, -frac * M0 * 0.5) for n in tip1], out=(tip1, 2),
            metric=ru((2, 0) if sfx == 'q' else (0, 2)), ref=ref,
            src='1/r = M/EI (ZZ Fig.7): tip %s' % {'q': 'uz; v = ux (-4.361)', 'h': 'ux; v = uz (7.639)',
                                                   'f': 'ux; v = uz (0)'}[sfx],
            **_dyn(0.17, F=1., slow=True))
        if sfx != 'q':     # 30 T1 ramp, 6 T1 hold (10 T1 does not settle)
            C['zz_rollup_' + sfx].update(Tr=30. * 0.17, T=36. * 0.17)
    C['zz_ipd_lin'] = dict(X=Xb, conn=cb, t=1., mat=mat, bcs=[('111 111', root)],
                           loads=[(n, 5, wv) for n, wv in zip(tip, wts)], out=(tip, 1),
                           ref=L * L / (2 * EI), src='beam ML^2/2EI (ZZ Fig.8 setup)', **_dyn(0.17))
    C['zz_ipd_q'] = dict(X=Xb, conn=cb, t=1., mat=mat, bcs=[('111 111', root)],
                         loads=[(n, 5, 0.25 * M0 * wv) for n, wv in zip(tip, wts)], out=([tip[1]], 1),
                         metric=lambda t, U, c, k=tip[1]: dict(u=float(U[-1, k, 1]), v=float(U[-1, k, 0])),
                         ref=r, src='1/r = M/EI (ZZ Fig.8): uy; v = ux (-4.361)', **_dyn(0.17, F=1., slow=True))
    # ---------------------------------------------------------- ZZ 7.4 torsion of a strip
    Xs, cs = grid(lambda s, r: (s, 0.25 * (r - 0.5), 0.), 10, 2)
    rs = [j * 11 for j in range(3)]
    ts = [j * 11 + 10 for j in range(3)]

    def twist(t, U, c):
        x = c['X'][None, ts] + U[:, ts]
        a = np.degrees(np.unwrap(np.arctan2(x[:, 2, 2] - x[:, 0, 2], x[:, 2, 1] - x[:, 0, 1])))
        return dict(u=float(a[-1]))
    for T, ref in ((3050., 90.), (6050., 180.)):
        C['zz_tors_%d' % ref] = dict(X=Xs, conn=cs, t=0.1, mat=dict(E=6.825e7, nu=0.3, rho=1.),
                                     bcs=[('111 111', rs)], loads=[(n, 3, T * wv) for n, wv in zip(ts, wts)],
                                     out=(ts, 2), metric=twist, ref=ref, src='ZZ Sec.7.4 text ("about")',
                                     **_dyn(1.2e-3, F=1., slow=True))
    # ---------------------------------------------------------- ZZ 7.5 / C4 thick cantilever
    zzp = {'4x1': 0.3284, '8x2': 0.3504, '16x4': 0.3552, 'dist': 0.3583}
    for key in ('4x1', '8x2', '16x4', 'dist'):
        if key == 'dist':
            xb, xt = [0, 16, 20, 28, 48], [0, 12, 24, 36, 48]
            X = np.array([[x, -6., 0] for x in xb] + [[x, 6., 0] for x in xt], float)
            conn = np.array([[i, i + 1, i + 6, i + 5] for i in range(4)])
            nx, ny = 4, 1
        else:
            nx, ny = map(int, key.split('x'))
            X, conn = grid(lambda s, r: (48. * s, 12. * (r - 0.5), 0.), nx, ny)
        m = nx + 1
        lft = [j * m for j in range(ny + 1)]
        rgt = [j * m + nx for j in range(ny + 1)]
        f = parabolic_tip(X[:, 1], rgt, 40., 12.)
        outn = [rgt[ny // 2]] if ny % 2 == 0 else [rgt[ny // 2], rgt[ny // 2 + 1]]
        C['zz_tc_' + key] = dict(X=X, conn=conn, t=1., mat=dict(E=30000., nu=0.25, rho=1.),
                                 bcs=merge_bcs(len(X), [('111 111', lft), ('001 110', range(len(X)))]),
                                 loads=[(n, 1, fv) for n, fv in zip(rgt, f)], out=(outn, 1), ref=0.3553,
                                 src='ZZ Table 3 exact (A84 0.3558); ZZ Present %.4f' % zzp[key], **_dyn(7.))
    # ---------------------------------------------------------- ZZ 7.6 twisted beam
    X, conn, root_, tipc = DB.twisted(8, 48)
    base = dict(X=X, conn=conn, t=0.32, mat=dict(E=29e6, nu=0.22, rho=2.5e-4), bcs=[('111 111', root_)],
                **_dyn(8.2e-3))
    C['zz_tb_fy_48'] = dict(base, loads=[(tipc, 1, 1.)], out=([tipc], 1), ref=5.424e-3,
                            src='MH exact; ZZ Table 4 Present 5.416e-3')
    C['zz_tb_fz_48'] = dict(base, loads=[(tipc, 2, 1.)], out=([tipc], 2), ref=1.754e-3,
                            src='MH exact; ZZ Table 4 Present 1.751e-3')
    X, conn, root_, tipc = DB.twisted(2, 12)
    C['zz_tb_dyn'] = dict(X=X, conn=conn, t=0.32, mat=dict(E=29e6, nu=0.22, rho=2.5e-4),
                          bcs=[('111 111', root_)], loads=[(tipc, 1, 1.)], out=([tipc], 1),
                          metric=lambda t, U, c, k=tipc: dict(u=float(U[:, k, 1].max()) / c['F'],
                                                              tpk=float(t[np.argmax(U[:, k, 1])])),
                          ref=0.010848, src='ZZ Sec.7.6 / Fig.12 (2 x static)', dyn=True,
                          Tr=0., T=0.012, alpha=0., F=1e-3)
    # ---------------------------------------------------------- ZZ 7.7 pinched hemisphere
    n = 16
    R = 10.
    Xh, ch = grid(lambda s, r: (R * math.sin(math.radians(90 - 72 * r)) * math.cos(math.pi / 2 * s),
                                R * math.sin(math.radians(90 - 72 * r)) * math.sin(math.pi / 2 * s),
                                R * math.cos(math.radians(90 - 72 * r))), n, n)
    m = n + 1
    A, B = 0, n                     # (R,0,0), (0,R,0)
    th0 = [j * m for j in range(m)]       # y = 0 plane
    th90 = [j * m + n for j in range(m)]  # x = 0 plane
    hb = merge_bcs(len(Xh), [('010 101', th0), ('100 011', th90)])

    def hemi(t, U, c):
        ua, ub = -U[-1, A, 0] / c['F'], U[-1, B, 1] / c['F']
        return dict(u=float(ua) if c['F'] == 1. else float(0.5 * (ua + ub)), uA=float(ua), uB=float(ub))
    hm = dict(X=Xh, conn=ch, t=0.04, mat=dict(E=6.825e7, nu=0.3, rho=1.), bcs=hb, out=([A, B], 0),
              metric=hemi)
    C['zz_hemi_lin'] = dict(hm, loads=[(A, 0, -1.), (B, 1, 1.)], ref=0.094,
                            src='MH Table 3 (quarter, F = 1)', **_dyn(5.))
    C['zz_hemi_nl'] = dict(hm, loads=[(A, 0, -400.), (B, 1, 400.)], ref=4.1,
                           src='ZZ Fig.14 (graph): A ~4.1, B ~8.1', **_dyn(5., F=1., slow=True))
    # ---------------------------------------------------------- ZZ 7.8 cylindrical panel, impulse
    Rc, Lc, nc, na = 2.94, 12.56, 16, 32
    Xc, cc = grid(lambda s, r: (Rc * math.sin(math.pi / 3 * s), Lc * r, Rc * math.cos(math.pi / 3 * s)),
                  nc, na)
    m = nc + 1
    crown = [j * m for j in range(na + 1)]
    edge = [j * m + nc for j in range(na + 1)]
    ends = list(range(m)) + [na * m + i for i in range(m)]
    cbc = merge_bcs(len(Xc), [('100 011', crown), ('111 111', edge), ('111 000', ends)])
    v0 = np.zeros_like(Xc)
    for k, x in enumerate(Xc):
        psi = math.atan2(x[0], x[2])
        if psi <= math.radians(30.) + 1e-6 and abs(x[1] - Lc / 2) <= 10.205 / 2 + 1e-3:
            v0[k] = -5650. * np.array([math.sin(psi), 0., math.cos(psi)])
    p1, p2 = crown[16], crown[24]

    def cyl(t, U, c):
        d1, d2 = -U[:, p1, 2], -U[:, p2, 2]
        return dict(u=float(d1.max()), u2=float(d2.max()), end1=float(d1[-1]), end2=float(d2[-1]))
    C['zz_cyl'] = dict(X=Xc, conn=cc, t=0.125,
                       mat=dict(E=10.5e6, nu=0.33, rho=2.5e-4, jc=(44000., 0., 1., 0., 0.)),
                       bcs=cbc, loads=[], v0=v0, out=([p1, p2], 2), metric=cyl, ref=1.2,
                       src='ZZ Fig.16 (graph): peak ~1.2-1.3 (Y=6.28), ~0.62-0.70 (Y=9.42)',
                       dyn=True, Tr=0., T=1e-3, alpha=0., F=1.)
    # ---------------------------------------------------------- C1 Cook at (48, 52)
    itw = {1: 14.065, 2: 20.682, 4: 22.984, 8: 23.626}
    for n in (1, 2, 4, 8, 16):
        X, conn, left, right, corner = DB.cook(n)
        outn = [right[n // 2]] if n % 2 == 0 else [right[0], right[-1]]
        C['c1_cook_%d' % n] = dict(X=X, conn=conn, t=1., mat=dict(E=1., nu=1. / 3., rho=1.0),
                                   bcs=[('111 111', left), ('001 110', [k for k in range(len(X))
                                                                        if k not in set(left)])],
                                   loads=[(k, 1, f) for k, f in DB.edge_loads(right, 1.)],
                                   out=(outn, 1), ref=23.91,
                                   src='ITW Sec.4.4%s' % (' (Table III D-type %.3f)' % itw[n] if n in itw else ''),
                                   **_dyn(480.))
    # ---------------------------------------------------------- C2 extension, twist
    for mesh in ('rect', 'trap', 'para'):
        X, conn, root, tip = DB.mh_cantilever(mesh)
        C['c2_ext_' + mesh] = dict(X=X, conn=conn, t=0.1, mat=dict(E=1e7, nu=0.3, rho=1.0),
                                   bcs=[('111 111', root)], loads=[(n, 0, 0.5) for n in tip], out=(tip, 0),
                                   ref=3.0e-5, src='MH Table 3', **_dyn(0.01))
    for ny in (1, 2, 4):
        X, conn = grid(lambda s, r: (6. * s, 0.2 * r, 0.), 6, ny)
        root = [j * 7 for j in range(ny + 1)]
        tip = [j * 7 + 6 for j in range(ny + 1)]
        tb, tt = tip[0], tip[-1]
        C['c2_twist_%d' % ny] = dict(
            X=X, conn=conn, t=0.1, mat=dict(E=1e7, nu=0.3, rho=1.0), bcs=[('111 111', root)],
            loads=[(tb, 2, -5.), (tt, 2, 5.)], out=([tb, tt], 2),
            metric=lambda t, U, c, tb=tb, tt=tt: dict(u=float(U[-1, tt, 2] - U[-1, tb, 2]) / 0.2 / c['F']),
            ref=0.03208, src='MH Table 3', **_dyn(0.02))
    # ---------------------------------------------------------- C3 curved beam
    for ny in (1, 2, 4):
        X, conn = grid(lambda s, r: ((4.12 + 0.2 * r) * math.cos(math.pi / 2 * s),
                                     (4.12 + 0.2 * r) * math.sin(math.pi / 2 * s), 0.), 6, ny)
        root = [j * 7 for j in range(ny + 1)]
        tip = [j * 7 + 6 for j in range(ny + 1)]
        base = dict(X=X, conn=conn, t=0.1, mat=dict(E=1e7, nu=0.25, rho=1.0), bcs=[('111 111', root)])
        C['c3_ip_%d' % ny] = dict(base, loads=[(n, 1, 1. / len(tip)) for n in tip], out=(tip, 1),
                                  ref=0.08734, src='MH Table 3', **_dyn(0.45))
        C['c3_oop_%d' % ny] = dict(base, loads=[(n, 2, 1. / len(tip)) for n in tip], out=(tip, 2),
                                   ref=0.5022, src='MH Table 3', **_dyn(1.0))
    for c in C.values():
        c.setdefault('presc', [])
        # both codes (QEPH, scale 0.9) blow up when an element edge is shorter than the thickness
        # (c2_twist_4, c3_ip_4: width 0.05, t = 0.1; zz_ipd_* 24 x 2: 0.5 vs t = 1): scale 0.3
        X = np.asarray(c['X'])
        e = np.asarray(c['conn'])
        hmin = min(np.linalg.norm(X[e[:, (k + 1) % 4]] - X[e[:, k]], axis=1).min() for k in range(4))
        if hmin < 0.99 * c['t']:
            c['dtf'] = 0.3
    return C


CASES = None


def cases():
    r"""The cases of this module (also inserted into ``drill_bench.cases()``)"""
    global CASES
    if CASES is None:
        CASES = _cases()
        DB.cases().update(CASES)
    return CASES


def _metric(c, t, U):
    if 'metric' in c:
        return c['metric'](t, U, c)
    nodes, dof = c['out']
    return _mean(list(nodes), dof)(t, U, c)


def _ramp(c, n=200):
    if c.get('dyn'):
        return np.array([0., 1e30]), np.array([1., 1.])
    t = np.linspace(0., c['Tr'], n)
    return np.append(t, 1e30), np.append(DB.smooth(t / c['Tr']), 1.)


def _ramp_rate(c, n=200):
    t = np.linspace(0., c['Tr'], n)
    s = t / c['Tr']
    return np.append(t, 1e30), np.append(30. * s * s * (1 - s) ** 2 / c['Tr'], 0.)


# ------------------------------------------------------------------------------- OpenRadioss
def run_or(name, idrill, ishell=24, N=5):
    r"""Run case ``name`` in OpenRadioss; returns dict(metric values, KE, IE, dt)"""
    c = cases()[name]
    path = os.path.join(RUNS, '%s_d%d' % (name, idrill))
    F = c['F']
    tf, ff = _ramp(c)
    funct = [(1, tf, ff)]
    cl = [(1, DIRS[d], [n], f * F) for n, d, f in c['loads']]
    imp = []
    if c['presc']:
        funct.append((2,) + _ramp_rate(c))
        for nodes, dofs, vals in c['presc']:
            for d, v in zip(dofs, vals):
                imp.append((2, DIRS[d], nodes, v * F))
    iv = []
    if c.get('v0') is not None:
        for k, v in enumerate(c['v0']):
            if np.any(v):
                iv.append(('TRA', tuple(v * F), [k]))
    nn = len(c['X'])
    th = sorted(set(int(n) for n in c['out'][0]))
    extra = ''
    if c['alpha'] > 0:
        ids = list(range(1, nn + 1))
        extra = '/GRNOD/NODE/999\nall\n' + ''.join(''.join('%10d' % i for i in ids[k:k + 10]) + '\n'
                                                   for k in range(0, nn, 10))
        extra += '/DAMP/1\ndamp\n%20s%20s%10d%10d%20s%20s\n' % ('%.10g' % c['alpha'], '0', 999, 0, '0', '0')
    write_deck(path, 'ZZ', c['X'], c['conn'], c['mat'], dict(ishell=ishell, N=N, t=c['t'], idrill=idrill),
               bcs=c['bcs'], cload=cl, impvel=imp, inivel=iv, funct=funct, th_nodes=th, th_shells=None,
               T=c['T'], dt_his=c['T'] / 400, extra_starter=extra,
               extra_engine='/DT\n%20s%20s\n' % ('%g' % c.get('dtf', 0.9), '%g' % (1e-9 * c['T'])))
    t0 = time.time()
    d = run(path, 'ZZ', th_nodes=th, th_shells=None)
    tt = d['time']
    U = np.full((len(tt), nn, 3), np.nan)
    for n in th:
        for k, ax in enumerate('XYZ'):
            U[:, n, k] = d['N%d.D%s' % (n, ax)]
    r = _metric(c, tt, U)
    r.update(KE=float(d['KINETIC ENERGY'][-1] + d['ROTATION ENERGY'][-1]), IE=float(d['INTERNAL ENERGY'][-1]),
             dt=float(np.median(d['TIME STEP'][1:])), tend=float(tt[-1]), wall=time.time() - t0)
    return r


# ------------------------------------------------------------------------------- crashproof
def run_ours(name, device='cpu', **kw):
    r"""Run case ``name`` with :class:`ShellQEPH` and the block keywords ``kw`` (passed through,
    e.g. ``drilling=1.`` or ``drilling_model='zhu'``); returns dict(metric values, KE, IE, dt)"""
    import torch
    from crashproof.explicit.model import CrashModel, Prescribed, Amplitude, Load
    from crashproof.explicit.solver import CrashSolver
    from crashproof.explicit.shell4 import ShellQEPH
    from crashproof.explicit.plane_stress import ElasticPlaneStress, J2JohnsonCookPlaneStress, JohnsonCookHardening
    from crashproof.explicit.damping import RayleighDamping, add_damping
    c = cases()[name]
    M = c['mat']
    if 'jc' in M:
        a, b, n, em, sm = M['jc']
        hk = dict(a=a, b=b, n=n)
        mat = J2JohnsonCookPlaneStress(M['E'], M['nu'], M['rho'], JohnsonCookHardening(**hk))
    else:
        mat = ElasticPlaneStress(M['E'], M['nu'], M['rho'])
    blk = ShellQEPH(c['conn'], c['t'], mat, N=5, **kw)
    F = c['F']
    tf, ff = _ramp(c)
    amp = Amplitude('table', t=tf, f=ff)
    pres = []
    for code, nodes in c['bcs']:
        dofs = tuple(i for i, ch in enumerate(code.replace(' ', '')) if ch == '1')
        pres.append(Prescribed(np.array(nodes), dofs))
    for nodes, dofs, vals in c['presc']:
        pres.append(Prescribed(np.array(nodes), tuple(dofs), kind='displacement',
                               value=np.array([vals], float) * F, amplitude=amp))
    loads = [Load(np.array([n]), d, fv * F, amp) for n, d, fv in c['loads']]
    nn = len(c['X'])
    v0 = c['v0'] * F if c.get('v0') is not None else None
    m = CrashModel(X0=np.array(c['X'], float), rot=np.ones(nn, bool), blocks=[blk], prescribed=pres,
                   loads=loads, T=c['T'], dt_factor=c.get('dtf', 0.9), v0=v0)
    if c['alpha'] > 0:
        add_damping(m, RayleighDamping(None, alpha=c['alpha']))
    s = CrashSolver(m, device=device)
    t0 = time.time()
    dts, ts, Us = [], [0.], [np.zeros((nn, 3))]
    every = max(1, int(c['T'] / 400 / s.dt))
    ext = float(np.ptp(np.asarray(c['X']), axis=0).max())
    while s.t < m.T * (1 - 1e-12):
        s.step()
        dts.append(s.dt)
        if len(dts) % 1000 == 0 and not bool((s.u.abs() < 1e3 * ext).all()):
            Us.append(np.full((nn, 3), np.nan))
            ts.append(s.t)
            break                          # blown up: the metric gives nan
        if len(dts) % every == 0:
            ts.append(s.t)
            Us.append(s.u.detach().cpu().numpy().copy())
    if np.isfinite(Us[-1]).all():
        ts.append(s.t)
        Us.append(s.u.detach().cpu().numpy().copy())
    r = _metric(c, np.array(ts), np.array(Us))
    r.update(KE=float(s.E['ALLKE']), IE=float(s.E['ALLIE']), dt=float(np.median(dts)), nsteps=len(dts),
             wall=time.time() - t0)
    return r


def _kwval(v):
    for f in (int, float):
        try:
            return f(v)
        except ValueError:
            pass
    return v


def _fmt(r):
    return ' '.join('%s %.6g' % (k, v) for k, v in r.items() if k not in ('dt', 'wall', 'nsteps', 'tend'))


def _last(fn, key):
    r"""Last record per key of a jsonl result file"""
    out = {}
    if os.path.exists(fn):
        for line in open(fn):
            r = json.loads(line)
            out[key(r)] = r
    return out


def table(zhu_kw='drilling_model=zhu'):
    r"""Results table of the docstring from ``RUNS/{or,ours}_results.jsonl``"""
    o = _last(os.path.join(RUNS, 'or_results.jsonl'), lambda r: (r['case'], r['idrill']))
    q = _last(os.path.join(RUNS, 'ours_results.jsonl'), lambda r: (r['case'], r['kw']))

    def v(r):
        if r is None:
            return '-'
        if 'error' in r:
            return 'err'
        if not np.isfinite(r['u']):
            return 'n.s.'
        return '%.4g' % r['u']

    def ke(r):
        if r is None or 'error' in r or not r.get('IE'):
            return '-'
        return '%.0e' % (r['KE'] / abs(r['IE']))
    lines = ['%-13s %-9s %-9s %-9s %-9s %-9s %-9s %-15s' % ('case', 'ref', 'OR0', 'OR1', 'Q', 'Q+pen', 'Zhu',
                                                           'KE/IE OR1,pen')]
    extra = []
    for n in cases():
        r0, r1 = o.get((n, 0)), o.get((n, 1))
        qd, qp, qz = q.get((n, 'default')), q.get((n, 'drilling=1')), q.get((n, zhu_kw))
        lines.append('%-13s %-9.4g %-9s %-9s %-9s %-9s %-9s %s,%s' % (n, cases()[n]['ref'], v(r0), v(r1), v(qd),
                                                                  v(qp), v(qz), ke(r1), ke(qp)))
        ks = [k for k in (r1 or {}) if k not in ('case', 'idrill', 'ref', 'u', 'KE', 'IE', 'dt', 'tend', 'wall',
                                                 'kw', 'nsteps', 'error')]
        for k in ks:
            extra.append('%s %s: ' % (n, k) + ', '.join('%.4g' % r[k] if r and k in r else '-'
                                                        for r in (r0, r1, qd, qp, qz)))
    return '\n'.join(lines) + '\n\nSecondary values (OR0, OR1, Q, Q+pen, Zhu):\n' + '\n'.join(extra)


if __name__ == '__main__':
    what = sys.argv[1]
    if what == 'table':
        print(table())
        sys.exit()
    args = sys.argv[2:]
    names = [a for a in args if '=' not in a] or list(cases())
    kw = {a.split('=', 1)[0]: _kwval(a.split('=', 1)[1]) for a in args if '=' in a}
    os.makedirs(RUNS, exist_ok=True)
    if what == 'list':
        for n in cases():
            print('%-14s ref %-10.5g %s' % (n, cases()[n]['ref'], cases()[n]['src']))
    elif what == 'or':
        for n in names:
            for idr in (0, 1):
                try:
                    r = run_or(n, idr)
                except Exception as e:     # noqa: BLE001  (a failed run is a result: n.s.)
                    r = dict(error=repr(e)[:200])
                rec = dict(case=n, idrill=idr, ref=cases()[n]['ref'], **r)
                print(json.dumps(rec), flush=True)
                with open(os.path.join(RUNS, 'or_results.jsonl'), 'a') as f:
                    f.write(json.dumps(rec) + '\n')
    elif what == 'ours':
        tag = ','.join('%s=%s' % kv for kv in sorted(kw.items())) or 'default'
        for n in names:
            try:
                r = run_ours(n, **kw)
            except Exception as e:         # noqa: BLE001
                r = dict(error=repr(e)[:200])
            rec = dict(case=n, kw=tag, ref=cases()[n]['ref'], **r)
            print(json.dumps(rec), flush=True)
            with open(os.path.join(RUNS, 'ours_results.jsonl'), 'a') as f:
                f.write(json.dumps(rec) + '\n')
