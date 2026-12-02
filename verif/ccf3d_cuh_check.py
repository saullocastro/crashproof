"""Check of the scalar C++ ccf3d (csrc/ccf3d.cuh) on the CPU (g++ via ctypes) against the
Fortran (gfortran replays written by verif/ccf3d_port_check.py under
runs/fextorch_verif/ccf3d/work/<case>/: out.txt = UMAT, vout.txt = VUMAT) and against the
torch port, on the 28 V1 paths.
  (a) VUMAT path replay with own state vs Fortran vumat_replay (stress, 31 SDVs)
  (b) one ccfcore step from the Fortran UMAT state of the previous increment
  (c) VUMAT path replay vs the torch port (vumat_ccf3d, per props group, batched)

    ~/bin/pyfex verif/ccf3d_cuh_check.py     (run ccf3d_port_check.py first)
Writes runs/fextorch_verif/ccf3d/cuh_check.csv
"""
import os
import sys
import csv
import ctypes
import subprocess

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ccf3d_port_check as P  # noqa: E402

CSRC = os.path.join(os.path.dirname(HERE), 'csrc')
LIB = os.path.join(P.BIN, 'libccf3d_host.so')


def build():
    os.makedirs(P.BIN, exist_ok=True)
    subprocess.run(['g++', '-O2', '-std=c++11', '-Wall', '-shared', '-fPIC', '-o', LIB,
                    os.path.join(CSRC, 'test', 'ccf3d_host.cpp')], check=True)
    return ctypes.CDLL(LIB)


def dp(a):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def main():
    lib = build()
    cases = P.load_cases()
    torch_v = P.batched_replay(cases, vumat=True)
    rows = []
    for i, c in enumerate(cases):
        d = os.path.join(P.WORK, c['name'])
        n = len(c['path'])
        out = np.loadtxt(os.path.join(d, 'out.txt')).reshape(n, 66)
        vout = np.loadtxt(os.path.join(d, 'vout.txt')).reshape(n, 37)
        sF, svF = out[:, :6], out[:, 6:30]
        sV, svV = vout[:, :6], vout[:, 6:]
        props = np.ascontiguousarray(c['props'], dtype=float)
        path = np.ascontiguousarray(c['path'], dtype=float)
        sC = np.zeros((n, 6))
        svC = np.zeros((n, 31))
        lib.replay_vumat(dp(props), ctypes.c_double(c['celent']), ctypes.c_double(1.0),
                         ctypes.c_int(n), dp(path), dp(sC), dp(svC))
        r = dict(case=c['name'], n=n)
        r['sig_err'], r['sdv_err'], r['sdv_worst'] = P.errs(sC, svC, sV, svV)
        r['bitwise_vs_fortran_vumat'] = int(np.array_equal(sC, sV) and np.array_equal(svC, svV))
        # one step from the Fortran state
        e0 = np.ascontiguousarray(np.vstack([np.zeros(6), path[:-1]]))
        de = np.ascontiguousarray(path - e0)
        s0 = np.ascontiguousarray(np.vstack([np.zeros(6), sF[:-1]]))
        sv = np.ascontiguousarray(np.vstack([np.zeros(24), svF[:-1]]))
        s1 = np.zeros((n, 6))
        cl = np.full(n, c['celent'])
        lib.core_batch(dp(props), ctypes.c_int(n), dp(e0), dp(de), dp(s0), dp(sv),
                       ctypes.c_double(1.0), dp(cl), dp(s1))
        r['onestep_sig_err'], r['onestep_sdv_err'], _ = P.errs(s1, sv, sF, svF)
        r['onestep_bitwise'] = int(np.array_equal(s1, sF) and np.array_equal(sv, svF))
        sT, svT = torch_v[i]
        r['vs_torch_sig_err'], r['vs_torch_sdv_err'], r['vs_torch_sdv_worst'] = \
            P.errs(sC, svC, sT, svT)
        rows.append(r)
        print({k: (('%.2e' % v) if isinstance(v, float) else v) for k, v in r.items()},
              flush=True)
    with open(os.path.join(P.OUT, 'cuh_check.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


if __name__ == '__main__':
    main()
