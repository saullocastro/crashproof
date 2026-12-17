// =======================================================================================
// fex_rigid_cuda.cu: CUDA build of the rigid-body updates of fex_rigid.h (module
// fex_rigid_cuda, built by crashproof/explicit/fused_rigid.py: nvcc -O3 -std=c++17 -arch=sm_80).
// One thread block per body: thread 0 does the 3x3 algebra of the body, the block the per-node
// work; the force sums are block reductions in a fixed order (deterministic). Functions as in
// fex_rigid_cpu.cpp; launches go to the current torch stream (no synchronisation).
// =======================================================================================
#include "fex_rigid_bind.h"
#include <c10/cuda/CUDAStream.h>

constexpr int NT = 256;

__global__ void k_velocity(fexr::RigidArrays B, fexr::NodeArrays N, const double* dtv) {
    int b = blockIdx.x;
    double dt = dtv[0];
    if (threadIdx.x == 0) fexr::rigid_velocity_body(B, N, b, dt, dtv[1]);
    __syncthreads();
    for (int k = B.nptr[b] + 1 + threadIdx.x; k < B.nptr[b + 1]; k += blockDim.x) fexr::rigid_velocity_node(B, N, b, k, dt);
}

__device__ void block_sums(const fexr::RigidArrays& B, const fexr::NodeArrays& N, int b) {
    __shared__ double s[9][NT];
    double acc[9] = {0., 0., 0., 0., 0., 0., 0., 0., 0.};
    for (int k = B.nptr[b] + threadIdx.x; k < B.nptr[b + 1]; k += NT) {
        double f[3], rf[3], mo[3];
        fexr::rigid_force_terms(B, N, b, k, f, rf, mo);
        for (int i = 0; i < 3; i++) {
            acc[i] += f[i];
            acc[3 + i] += rf[i];
            acc[6 + i] += mo[i];
        }
    }
    for (int i = 0; i < 9; i++) s[i][threadIdx.x] = acc[i];
    __syncthreads();
    for (int h = NT / 2; h > 0; h >>= 1) {
        if ((int)threadIdx.x < h)
            for (int i = 0; i < 9; i++) s[i][threadIdx.x] += s[i][threadIdx.x + h];
        __syncthreads();
    }
    if (threadIdx.x == 0)
        for (int i = 0; i < 3; i++) {
            B.F[3 * b + i] = s[i][0];
            B.Mc[3 * b + i] = s[3 + i][0] + s[6 + i][0];
        }
    __syncthreads();
}

__global__ void k_collect(fexr::RigidArrays B, fexr::NodeArrays N) { block_sums(B, N, blockIdx.x); }

__global__ void k_acceleration(fexr::RigidArrays B, fexr::NodeArrays N, const double* dtv) {
    int b = blockIdx.x;
    block_sums(B, N, b);
    if (threadIdx.x == 0) fexr::rigid_acceleration_body(B, N, b, dtv[0]);
    __syncthreads();
    for (int k = B.nptr[b] + 1 + threadIdx.x; k < B.nptr[b + 1]; k += blockDim.x) fexr::rigid_acceleration_node(B, N, b, k);
}

__global__ void k_reactions(fexr::RigidArrays B, fexr::NodeArrays N) {
    int b = blockIdx.x;
    for (int k = B.nptr[b] + threadIdx.x; k < B.nptr[b + 1]; k += blockDim.x) fexr::rigid_reaction_node(B, N, b, k);
}

static void velocity(std::vector<torch::Tensor> body, std::vector<torch::Tensor> node, torch::Tensor dtv) {
    fexr::RigidArrays B = fexr::make_body(body);
    fexr::NodeArrays N = fexr::make_nodes(node);
    if (B.nb == 0) return;
    k_velocity<<<B.nb, NT, 0, c10::cuda::getCurrentCUDAStream()>>>(B, N, dtv.data_ptr<double>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

static void collect(std::vector<torch::Tensor> body, std::vector<torch::Tensor> node) {
    fexr::RigidArrays B = fexr::make_body(body);
    fexr::NodeArrays N = fexr::make_nodes(node);
    if (B.nb == 0) return;
    k_collect<<<B.nb, NT, 0, c10::cuda::getCurrentCUDAStream()>>>(B, N);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

static void acceleration(std::vector<torch::Tensor> body, std::vector<torch::Tensor> node, torch::Tensor dtv) {
    fexr::RigidArrays B = fexr::make_body(body);
    fexr::NodeArrays N = fexr::make_nodes(node);
    if (B.nb == 0) return;
    k_acceleration<<<B.nb, NT, 0, c10::cuda::getCurrentCUDAStream()>>>(B, N, dtv.data_ptr<double>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

static void reactions(std::vector<torch::Tensor> body, std::vector<torch::Tensor> node) {
    fexr::RigidArrays B = fexr::make_body(body);
    fexr::NodeArrays N = fexr::make_nodes(node);
    if (B.nb == 0) return;
    k_reactions<<<B.nb, NT, 0, c10::cuda::getCurrentCUDAStream()>>>(B, N);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("velocity", &velocity);
    m.def("acceleration", &acceleration);
    m.def("collect", &collect);
    m.def("reactions", &reactions);
}
