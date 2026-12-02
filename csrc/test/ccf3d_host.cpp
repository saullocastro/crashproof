// =======================================================================================
// ccf3d_host.cpp: CPU harness of csrc/ccf3d.cuh, loaded with ctypes by
// tests/test_ccf3d_cuh.py and verif/ccf3d_cuh_check.py to compare the C++ port with the
// gfortran VUMAT. Build (host, no FMA contraction, so the Fortran rounding is kept):
//   g++ -O2 -std=c++11 -shared -fPIC -o libccf3d_host.so ccf3d_host.cpp
// All arrays are contiguous float64, ccfcore order 11, 22, 33, 12, 13, 23, engineering
// shear; units of ccf3d.cuh (N, mm, s, MPa).
// =======================================================================================
#include "../ccf3d.cuh"

extern "C" {

// ccf3d_props_size: sizeof(CCF3DProps) in bytes (a check of the layout seen from Python).
int ccf3d_props_size() { return (int)sizeof(CCF3DProps); }

// replay_vumat: VUMAT replay of a total-strain path with its own state, as
// verif/vumat_replay.f does with the Fortran VUMAT.
//
// Parameters:
//   props   (23,) PROPS 1-23
//   celent  characteristic length [mm]
//   dt      time increment [s]
//   n       number of steps
//   path    (n, 6) total strain at the end of each step
//   s_out   out, (n, 6) stress after each step [MPa]
//   sv_out  out, (n, 31) SDV 1-31 after each step
// Notes:
//   Starts from zero stress and state; step k applies de = path[k] - SDV 25-30.
void replay_vumat(const double* props, double celent, double dt, int n, const double* path,
                  double* s_out, double* sv_out)
{
    CCF3DProps p;
    ccf3d_init(props, p);
    double s0[6] = {0, 0, 0, 0, 0, 0}, sv[31], de[6], s1[6];
    for (int i = 0; i < 31; ++i) sv[i] = 0.0;
    for (int k = 0; k < n; ++k) {
        for (int i = 0; i < 6; ++i) de[i] = path[6*k + i] - sv[24 + i];
        ccf3d_vumat(p, de, s0, sv, dt, celent, s1);
        for (int i = 0; i < 6; ++i) { s0[i] = s1[i]; s_out[6*k + i] = s1[i]; }
        for (int i = 0; i < 31; ++i) sv_out[31*k + i] = sv[i];
    }
}

// core_batch: independent ccf3d_core calls on n points (one increment each).
//
// Parameters:
//   props   (23,) PROPS 1-23
//   n       number of points
//   e0, de, s0  (n, 6) start strain, strain increment, start stress [MPa]
//   sv      (n, 24) SDV 1-24, updated in place
//   dt      time increment [s]
//   celent  (n,) characteristic lengths [mm]
//   s1      out, (n, 6) stress [MPa]
void core_batch(const double* props, int n, const double* e0, const double* de,
                const double* s0, double* sv, double dt, const double* celent, double* s1)
{
    CCF3DProps p;
    ccf3d_init(props, p);
    for (int k = 0; k < n; ++k)
        ccf3d_core(p, e0 + 6*k, de + 6*k, s0 + 6*k, sv + 24*k, dt, celent[k], s1 + 6*k);
}

}
