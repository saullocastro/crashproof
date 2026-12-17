// =======================================================================================
// fex_cuda.cu: CUDA build of the fused increment of fex_core.h and the material table in
// constant memory.
//
// Kernels of an increment (advance): k_predict (nodes); the element routine, one kernel per
// material kind (k_element_kind, the type and frame fixed at compile time so that the light
// J2 elements are not held to the register allocation of ccf3d), with the ccf3d plane search
// in a separate pass (k_probe, k_search: the few points that need the 180-angle search would
// otherwise stall whole warps of the element kernel); k_force (nodes). The results are
// bit-identical to the single element kernel k_element (runs/kernel_profile of the paper
// project, D147): the per-point arithmetic is the same code, only the threads that run it
// change.
//
// A torch C++/CUDA extension (module fex_cuda) built by crashproof/fused.py (_ext) with
// torch.utils.cpp_extension.load: host g++ -O3 -DFEX_HAVE_CCF3D -std=c++17; nvcc -O3
// -DFEX_HAVE_CCF3D -std=c++17 -arch=sm_80 -lineinfo, plus -fmad=false when the environment
// variable FEX_NOFMAD is set (nvcc otherwise contracts a*b+c into FMA, which changes the
// last bits against the CPU build). TORCH_CUDA_ARCH_LIST defaults to 8.0 so that a module
// built on a node without a GPU is reused on an A100 (sm_80). Cached in
// $FEX_BUILD_DIR/cuda (default ~/.cache/crashproof_build/cuda). Python entry points: set_mats,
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
    if (n == 0 && A.srch_n) { *A.srch_n = 0; *A.pcnt_cur = 0; }   // lists of this increment: empty
}
// k_element: element, one thread per element e; the materials are read from c_mats.
// Arguments as element.
__global__ void k_element(fex::Arrays A, double dt) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < A.ne) fex::element(A, c_mats, e, dt);
}
// k_element_kind: element for the n elements list[0..n-1] of one material kind, with the type
// and frame fixed at compile time (element<MT, GN>): the kernel of a kind holds only its own
// material code, so a light kind (J2) is not limited by the registers of a heavy one (ccf3d).
// MODE: see element (1 probe, 2 with the plane-search results of k_search).
template <int MT, int GN, int MODE = 0>
__global__ void k_element_kind(fex::Arrays A, const int32_t* list, int n, double dt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) fex::element<MT, GN, MODE>(A, c_mats, list[i], dt);
}
#ifdef FEX_HAVE_CCF3D
// k_probe: element<CCF, 1, 1> (probe) of the elements A.plist_prv (those whose plane bound
// failed in the previous increment), grid-stride over their count.
__global__ void k_probe(fex::Arrays A, double dt) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < *A.pcnt_prv; i += gridDim.x * blockDim.x)
        fex::element<fex::CCF, 1, 1>(A, c_mats, A.plist_prv[i], dt);
}
// k_search: the ccf3d plane search of the points of A.srch_list, one thread per point: the
// ccf3d update of the point (MODE 3, the same code as the element kernel up to the search, on
// the strain increment the probe stored) stops after the search and leaves phi2, alpha, sn in
// the slot, stamped in A.sdone. Every thread of a warp runs the same 180-angle search, so
// the warps do not idle on the few points that need it.
__global__ void k_search(fex::Arrays A, double dt) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < *A.srch_n; i += gridDim.x * blockDim.x) {
        int pt = A.srch_list[i];
        fex::srch_t* sl = A.srch + 9 * pt;
        fex::srch_t de[6], s0[6] = {0, 0, 0, 0, 0, 0}, s1[6];
        for (int k = 0; k < 6; k++) de[k] = sl[k];
        if (ccf3d_vumat<3>(c_mats.m[A.emat[pt / 8]].ccf, de, s0, A.sdv + (size_t)fex::NS * pt, dt, 0., s1, sl))
            A.sdone[pt] = A.stamp;
    }
}
#endif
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
//   block_e  threads per block of the element kernels (FusedSolver default 64)
//   block_n  threads per block of k_predict and k_force (default 128)
//   elist    int32 CUDA tensor (ne,): element indices grouped by material kind (FusedSolver)
//   kseg     flattened triples (kind, start, end) of the ranges of elist: kind 1 J2 with the
//            Jaumann frame, 2 ccf3d with the Green-Naghdi frame, 0 any other (generic
//            k_element_kind<-1, -1>); empty: one k_element launch over all elements
// Returns:
//   [t, dt_prev] after the last increment (host values; the launches are asynchronous)
// Notes:
//   Per increment the host evaluates the amplitude at t + dt and launches, on the current
//   torch CUDA stream: k_predict; for the ccf3d kind, k_probe on the elements whose plane
//   bound failed in the previous increment and k_search on the points the probe found; the
//   element kernel of each kind (the ccf3d one takes the search results stamped for this
//   increment and searches inline any point the probe did not foresee, which keeps the
//   result exact; it collects the elements to probe in the next increment); k_force. The
//   stream order separates the phases, so no device synchronisation is needed between
//   increments. The search buffers live for one call (the first increment of a call
//   probes nothing). The launch check runs once after the loop.
std::vector<double> advance(std::vector<torch::Tensor> T, int64_t ne, int64_t nn, double b1, double b2,
                            int64_t del_any, double jdel, int64_t del_inv, double t, double dt_prev, double dt, double T_amp, int64_t n_inc,
                            int64_t block_e, int64_t block_n, torch::Tensor elist, std::vector<int64_t> kseg) {
    fex::Arrays A = fex::make_arrays(T, ne, nn, b1, b2, del_any, jdel, del_inv);
    auto stream = c10::cuda::getCurrentCUDAStream();
    int ge = (A.ne + block_e - 1) / block_e, gn = (A.nn + block_n - 1) / block_n;
    TORCH_CHECK(kseg.empty() || (elist.is_cuda() && elist.scalar_type() == torch::kInt32 && elist.numel() == A.ne),
                "elist: int32 CUDA tensor of ne entries");
    const int32_t* el = kseg.empty() ? nullptr : elist.data_ptr<int32_t>();
    // plane-search slots for the ccf3d / Green-Naghdi kind (2): probe, search, then the elements
    int64_t nccf = 0;
    for (size_t s = 0; s + 2 < kseg.size(); s += 3)
        if (kseg[s] == 2) nccf += kseg[s + 2] - kseg[s + 1];
    torch::Tensor srch, ibuf;
    int32_t *pl[2] = {nullptr, nullptr}, *pc[2] = {nullptr, nullptr};
#ifdef FEX_HAVE_CCF3D
    if (nccf > 0) {
        // slots; int32 buffer: srch_n, pcnt[2], srch_list (8 nccf), plist[2] (nccf each), sdone (8 ne)
        auto o = T[0].options();
        srch = torch::empty({(int64_t)A.ne * 8 * 9}, o.dtype(c10::CppTypeToScalarType<fex::srch_t>::value));
        ibuf = torch::zeros({3 + 8 * nccf + 2 * nccf + 8 * (int64_t)A.ne}, o.dtype(torch::kInt32));
        int32_t* b = ibuf.data_ptr<int32_t>();
        A.srch = srch.data_ptr<fex::srch_t>();
        A.srch_n = b; pc[0] = b + 1; pc[1] = b + 2;
        A.srch_list = b + 3;
        pl[0] = A.srch_list + 8 * nccf; pl[1] = pl[0] + nccf;
        A.sdone = pl[1] + nccf;
    }
#endif
    for (int64_t k = 0; k < n_inc; k++) {
        double amp, ampdd;
        fex::smooth_step(t + dt, T_amp, amp, ampdd);
        double dtavg = 0.5 * (dt + dt_prev);
        if (A.srch) {   // this increment collects into list k % 2 and probes the other
            int c = (int)(k & 1);
            A.plist_cur = pl[c]; A.pcnt_cur = pc[c]; A.plist_prv = pl[1 - c]; A.pcnt_prv = pc[1 - c];
            A.stamp = (int)(k + 1);
        }
        k_predict<<<gn, block_n, 0, stream>>>(A, dt, dtavg, amp);
        if (kseg.empty()) k_element<<<ge, block_e, 0, stream>>>(A, dt);
#ifdef FEX_HAVE_CCF3D
        for (size_t s = 0; s + 2 < kseg.size(); s += 3) {
            int n = (int)(kseg[s + 2] - kseg[s + 1]);
            if (kseg[s] != 2 || n <= 0) continue;
            int gp = (int)std::min<int64_t>((n + block_e - 1) / block_e, 128);
            k_probe<<<gp, block_e, 0, stream>>>(A, dt);
            k_search<<<(int)std::min<int64_t>((8 * (int64_t)n + 63) / 64, 256), 64, 0, stream>>>(A, dt);
        }
#endif
        for (size_t s = 0; s + 2 < kseg.size(); s += 3) {
            int n = (int)(kseg[s + 2] - kseg[s + 1]);
            if (n <= 0) continue;
            const int32_t* L = el + kseg[s + 1];
            int g = (n + block_e - 1) / block_e;
            if (kseg[s] == 1) k_element_kind<fex::J2, 0><<<g, block_e, 0, stream>>>(A, L, n, dt);
#ifdef FEX_HAVE_CCF3D
            else if (kseg[s] == 2) k_element_kind<fex::CCF, 1, 2><<<g, block_e, 0, stream>>>(A, L, n, dt);
#endif
            else k_element_kind<-1, -1><<<g, block_e, 0, stream>>>(A, L, n, dt);
        }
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
