// CUDA build of the fused increment: three kernels per increment, materials in constant memory
#include "fex_bind_common.h"
#include <c10/cuda/CUDAStream.h>

__constant__ fex::Mats c_mats;

__global__ void k_predict(fex::Arrays A, double dt, double dtavg, double amp) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n < A.nn) fex::node_predict(A, n, dt, dtavg, amp);
}
__global__ void k_element(fex::Arrays A, double dt) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < A.ne) fex::element(A, c_mats, e, dt);
}
__global__ void k_force(fex::Arrays A, double ampdd) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n < A.nn) fex::node_force(A, n, ampdd);
}

void set_mats(std::vector<int64_t> types, std::vector<int64_t> gn, std::vector<double> lam,
              std::vector<double> mu, std::vector<double> sy, torch::Tensor C, torch::Tensor ccf) {
    fex::Mats M = fex::make_mats(types, gn, lam, mu, sy, C, ccf);
    cudaMemcpyToSymbol(c_mats, &M, sizeof(fex::Mats));
}

std::vector<double> advance(std::vector<torch::Tensor> T, int64_t ne, int64_t nn, double b1, double b2,
                            int64_t del_any, double jdel, int64_t del_inv, double t, double dt_prev, double dt, double T_amp, int64_t n_inc,
                            int64_t block_e, int64_t block_n) {
    fex::Arrays A = fex::make_arrays(T, ne, nn, b1, b2, del_any, jdel, del_inv);
    auto stream = c10::cuda::getCurrentCUDAStream();
    int ge = (A.ne + block_e - 1) / block_e, gn = (A.nn + block_n - 1) / block_n;
    for (int64_t k = 0; k < n_inc; k++) {
        double amp, ampdd;
        fex::smooth_step(t + dt, T_amp, amp, ampdd);
        double dtavg = 0.5 * (dt + dt_prev);
        k_predict<<<gn, block_n, 0, stream>>>(A, dt, dtavg, amp);
        k_element<<<ge, block_e, 0, stream>>>(A, dt);
        k_force<<<gn, block_n, 0, stream>>>(A, ampdd);
        t += dt;
        dt_prev = dt;
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {t, dt_prev};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("set_mats", &set_mats);
    m.def("advance", &advance);
}
