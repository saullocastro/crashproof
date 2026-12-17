"""LEFM (Timoshenko beams, Williams chi for the DCB) against Abaqus, CohesiveContact and Cohesive8
on the h = 1.5 mm specimen of the Abaqus comparison (smoothed forces at a few openings)."""
import sys, numpy as np
sys.path.insert(0, '.')
import strips as S
S.set_variant(1.5, 0.005, 0.008)
for case in ('dcb', 'enf'):
    for sh in (0., S.chi_williams() * S.h if case == 'dcb' else 0.):
        c = S.lefm_curve(case, sh)
        print(case, 'shift %.3f' % sh, 'C0 %.4g Pc %.4g Dc %.4g' % (c['C0'], c['Pc'], c['Dc']), 'P at D=10/15: %.4g' % np.interp(10. if case=='dcb' else 5.5, c['D'], c['P']))
    o = np.loadtxt('results/%s_cc_dx3.125_h1.5_T0.005.csv' % case, delimiter=',')
    D, P = o[:, 1], o[:, 2]
    k = np.searchsorted(D, 1.0); print('  cc secant at D=1:', P[k] / D[k], ' 1/C0=', 1 / S.lefm_curve(case)['C0'])
import compare_abaqus as C, os
run = os.path.expanduser('~/work/runs_cp_cohesive_contact/abaqus')
for case, Ds in (('dcb', (8., 10., 12., 14.)), ('enf', (2., 4., 5.))):
    Da, Pa, E = C.abaqus(run, case, case + C.ABQ, 3.125); Da, Pa = C.smooth(Da, Pa)
    rows = {'abq': (Da, Pa)}
    for k in ('cc', 'coh8'):
        D, P, _ = C.crashproof(case, 3.125, k); rows[k] = C.smooth(D, P)
    c = S.lefm_curve(case, S.chi_williams() * S.h if case == 'dcb' else 0.)
    for d in Ds:
        print(case, d, 'LEFM %.4g' % np.interp(d, c['D'], c['P']) if d > c['Dc'] else 'LEFM(lin) %.4g' % (d / c['C0']),
              ' '.join('%s %.4g' % (k, np.interp(d, *v)) for k, v in rows.items()))
