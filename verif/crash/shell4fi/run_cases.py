r"""Run the OpenRadioss comparisons of :mod:`fi_cases` for a list of cases, with the numerical
damping off in both codes (``dn = 1e-8``, runs ``runs/<name>_dn0``) and/or with the default
``dn = 0.001`` (runs ``runs/<name>``); print one line per case.

Usage: ``python run_cases.py {dn0,default,both} name ...``
"""
import sys

import fi_cases as F

if __name__ == '__main__':
    mode = sys.argv[1]
    for n in sys.argv[2:]:
        if mode in ('dn0', 'both'):
            print('dn=0     ', end='')
            F.compare(n, prop=dict(dn=1e-8), tag='_dn0', dn=1e-8)
        if mode in ('default', 'both'):
            print('dn=0.001 ', end='')
            F.compare(n)
