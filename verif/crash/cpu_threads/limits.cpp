// limits.cpp: what the machine gives with 1 to 8 threads, to compare the gain of the solver with
//   core    additions and multiplications in registers (512 bit): falls only with the clock frequency
//   triad   a = b + s c on arrays of the given size in all (MB), per thread or shared: memory bandwidth, GB/s with the write-allocate
//   region  start and end of an empty parallel region, microseconds
// g++ -O3 -march=native -fopenmp limits.cpp -o limits; GOMP_CPU_AFFINITY="0 2 4 ..." ./limits MB
#include <omp.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <memory>

int main(int argc, char** argv) {
    const double mb = argc > 1 ? atof(argv[1]) : 300.;
    const long n = (long)(mb * 1e6 / 24.);
    const int most = omp_get_max_threads();
    std::unique_ptr<double[]> a(new double[n]), b(new double[n]), c(new double[n]);
#pragma omp parallel for schedule(static)
    for (long i = 0; i < n; i++) { a[i] = 0.; b[i] = 1.; c[i] = 2.; }
    double core1 = 0., tri1 = 0.;
    for (int k : {1, 2, 4, 6, 8}) {
        if (k > most) break;
        omp_set_num_threads(k);
        double core = 1e9, tri = 1e9, reg = 1e9, sink = 0.;
        for (int rep = 0; rep < 5; rep++) {
            double t = omp_get_wtime();
#pragma omp parallel reduction(+ : sink)
            {
                double x[32];
                for (int i = 0; i < 32; i++) x[i] = 1. + 1e-3 * i;
                for (long q = 0; q < 20000000; q++)
                    for (int i = 0; i < 32; i++) x[i] = x[i] * 0.999999 + 1e-6;
                for (double y : x) sink += y;
            }
            core = std::min(core, omp_get_wtime() - t);
            t = omp_get_wtime();
            for (int r = 0; r < 4; r++) {
#pragma omp parallel for schedule(static)
                for (long i = 0; i < n; i++) a[i] = b[i] + 0.5 * c[i];
            }
            tri = std::min(tri, (omp_get_wtime() - t) / 4);
            t = omp_get_wtime();
            for (int r = 0; r < 1000; r++) {
#pragma omp parallel
                { asm volatile("" ::: "memory"); }
            }
            reg = std::min(reg, (omp_get_wtime() - t) / 1000);
        }
        if (k == 1) { core1 = core; tri1 = tri; }
        printf("%d threads: core %.3f s, gain %.2f; triad %.0f MB %.1f GB/s, gain %.2f; region %.2f us%s\n", k, core, k * core1 / core, mb, 32. * n / tri * 1e-9, tri1 / tri, 1e6 * reg,
               sink == 0. ? " " : "");
    }
}
