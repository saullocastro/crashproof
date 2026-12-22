"""Compare crashproof (<case>_cp.csv) with Abaqus/Explicit (<case>_hist.csv) for the fastener cases

    pyfex compare_runs.py <run dir> <case> [...]

Prints, per case: peak reaction force of the loaded reference node along the loading direction,
its displacement at the peak, the displacement at failure of the first (and last) connector,
the energy to failure (external work at the failure of the last connector), ALLDMD at the end,
and writes <case>_cmp.csv (load-displacement of both codes, resampled on the Abaqus times).
"""
import csv, os, sys
import numpy as np

DIR = {'lap': 1, 'ct': 3, 'hat': 3}


def abq(d, c):
    r = list(csv.reader(open(os.path.join(d, c, c + '_hist.csv'))))
    h, a = r[0], np.array(r[1:], float)
    cols = lambda k: [i for i, x in enumerate(h) if x.endswith('|' + k)]
    one = lambda k: a[:, cols(k)[0]]
    return h, a, one, cols


def main(d, cases):
    out = []
    for c in cases:
        k = DIR[c.split('_')[0]]
        h, a, one, cols = abq(d, c)
        t = a[:, 0]
        Ua, Fa = one('U%d' % k), one('RF%d' % k)
        dmg = a[:, cols('CDMG3')] if cols('CDMG3') else a[:, cols('CDMG1')]
        b = np.genfromtxt(os.path.join(d, c, c + '_cp.csv'), delimiter=',', names=True)
        Uc, Fc = b['U%d' % k], b['RF%d' % k]
        sgn = np.sign(Ua[np.argmax(np.abs(Ua))])
        Ua, Fa, Uc, Fc = sgn * Ua, sgn * Fa, sgn * Uc, sgn * Fc
        dn = [n for n in b.dtype.names if n.startswith('d_')]
        D = np.stack([b[n] for n in dn], 1)

        def fail_u(U, Dm):
            first = np.argmax((Dm >= 1).any(1)) if (Dm >= 1).any() else None
            last = np.argmax((Dm >= 1).all(1)) if (Dm >= 1).all(1).any() else None
            return (U[first] if first is not None else np.nan, U[last] if last is not None else np.nan,
                    first, last)
        ua1, ua2, ia1, ia2 = fail_u(Ua, dmg)
        uc1, uc2, ic1, ic2 = fail_u(Uc, D)
        # energy to failure: work of the reference-node force up to the last failure
        Wa = np.trapezoid(Fa[:ia2 + 1], Ua[:ia2 + 1]) if ia2 is not None else np.nan
        Wc = np.trapezoid(Fc[:ic2 + 1], Uc[:ic2 + 1]) if ic2 is not None else np.nan
        ipa, ipc = np.argmax(Fa), np.argmax(Fc)
        dmda = one('ALLDMD')[-1]
        dmdc = b['ALLDMD'][-1]
        row = dict(case=c, Fpk_abq=Fa[ipa], Fpk_cp=Fc[ipc], dF=100 * (Fc[ipc] / Fa[ipa] - 1),
                   upk_abq=Ua[ipa], upk_cp=Uc[ipc], ufail1_abq=ua1, ufail1_cp=uc1, ufail_abq=ua2, ufail_cp=uc2,
                   du=100 * (uc2 / ua2 - 1), W_abq=Wa, W_cp=Wc, dW=100 * (Wc / Wa - 1), DMD_abq=dmda, DMD_cp=dmdc)
        out.append(row)
        print(('%-6s Fpk %8.1f / %8.1f (%+.1f%%)  u@pk %.3f / %.3f  u_fail(first) %.3f / %.3f  u_fail(all) %.3f / %.3f '
               '(%+.1f%%)  W %.0f / %.0f (%+.1f%%)  ALLDMD %.1f / %.1f') % (
            c, Fa[ipa], Fc[ipc], row['dF'], Ua[ipa], Uc[ipc], ua1, uc1, ua2, uc2, row['du'], Wa, Wc, row['dW'],
            dmda, dmdc))
        Fci = np.interp(t, b['time'], Fc)
        Uci = np.interp(t, b['time'], Uc)
        np.savetxt(os.path.join(d, c, c + '_cmp.csv'), np.stack([t, Ua, Fa, Uci, Fci], 1), delimiter=',',
                   header='time,U_abq,F_abq,U_cp,F_cp', comments='')
    return out


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
