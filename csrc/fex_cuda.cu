// =======================================================================================
// fex_cuda.cu: CUDA build of the fused increment of fex_core.h, three kernels per increment
// and the material table in constant memory.
//
// A torch C++/CUDA extension (module fex_cuda) built by fextorch/fused.py (_ext) with
// torch.utils.cpp_extension.load: host g++ -O3 -DFEX_HAVE_CCF3D -std=c++17; nvcc -O3
// -DFEX_HAVE_CCF3D -std=c++17 -arch=sm_80 -lineinfo, plus -fmad=false when the environment
// variable FEX_NOFMAD is set (nvcc otherwise contracts a*b+c into FMA, which changes the
// last bits against the CPU build). TORCH_CUDA_ARCH_LIST defaults to 8.0 so that a module
// built on a node without a GPU is reused on an A100 (sm_80). Cached in
// $FEX_BUILD_DIR/cuda (default ~/.cache/fex_build/cuda). Python entry points: set_mats,
// advance.
// =======================================================================================
#include "fex_bind_common.h"
#include <c10/cuda/CUDAStream.h>

__constant__ fex::Mats c_mats;   // material table, set by set_mats (cudaMemcpyToSymbol)

// k_predict: node_predict, one thread per node n = blockIdx.x * blockDim.x + threadIdx.x.
// Arguments as node_predict.
__global__ void k_predict(fex::Arrays A, FEX_NODE_T dt, FEX_NODE_T dtavg, FEX_NODE_T amp) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n < A.nn) fex::node_predict(A, n, dt, dtavg, amp);
}
// k_element: element, one thread per element e; the materials are read from c_mats.
// Arguments as element.
__global__ void k_element(fex::Arrays A, double dt) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < A.ne) fex::element(A, c_mats, e, dt);
}
// k_force: node_force, one thread per node n (deterministic gather, no atomics).
// Arguments as node_force.
__global__ void k_force(fex::Arrays A, FEX_NODE_T ampdd) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n < A.nn) fex::node_force(A, n, ampdd);
}

// set_mats: build the material table (make_mats, on the host) and copy it to c_mats. Call
// once per model before advance; the arguments are those of make_mats. The table is
// global to the module: one model's materials at a time.
void set_mats(std::vector<int64_t> types, std::vector<int64_t> gn, std::vector<double> lam,
              std::vector<double> mu, std::vector<double> sy, torch::Tensor C, torch::Tensor ccf,
              std::vector<int64_t> dels) {
    fex::Mats M = fex::make_mats(types, gn, lam, mu, sy, C, ccf, dels);
    cudaMemcpyToSymbol(c_mats, &M, sizeof(fex::Mats));
}

// advance: n_inc explicit increments of size dt, in place on the state tensors.
//
// Parameters:
//   T, ne, nn, b1, b2, del_any, jdel, del_inv  as make_arrays (29 CUDA tensors)
//   t        time at the start [time]
//   dt_prev  previous increment [time] (0 before the first increment)
//   dt       increment, the same for all n_inc increments [time]
//   T_amp    ramp time of the smooth-step amplitude [time]
//   n_inc    number of increments
//   block_e  threads per block of k_element (FusedSolver default 64)
//   block_n  threads per block of k_predict and k_force (default 128)
// Returns:
//   [t, dt_prev] after the last increment (host values; the launches are asynchronous)
// Notes:
//   Per increment the host evaluates the amplitude at t + dt and launches k_predict,
//   k_element and k_force on the current torch CUDA stream; the stream order separates the
//   three phases, so no device synchronisation is needed between increments. The launch
//   check runs once after the loop.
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
