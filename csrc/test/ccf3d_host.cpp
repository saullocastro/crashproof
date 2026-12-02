// CPU harness of csrc/ccf3d.cuh for ctypes (verif/ccf3d_cuh_check.py):
// g++ -O2 -std=c++11 -shared -fPIC -o libccf3d_host.so ccf3d_host.cpp
#include "../ccf3d.cuh"

extern "C" {

int ccf3d_props_size() { return (int)sizeof(CCF3DProps); }

// VUMAT replay of a total-strain path with own state (as verif/vumat_replay.f)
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

// independent ccfcore calls on n points (sv: n x 24, updated in place)
void core_batch(const double* props, int n, const double* e0, const double* de,
                const double* s0, double* sv, double dt, const double* celent, double* s1)
{
    CCF3DProps p;
    ccf3d_init(props, p);
    for (int k = 0; k < n; ++k)
        ccf3d_core(p, e0 + 6*k, de + 6*k, s0 + 6*k, sv + 24*k, dt, celent[k], s1 + 6*k);
}

}
