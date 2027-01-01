// =======================================================================================
// fex_rigid_cuda.cpp: CUDA build of the rigid-body updates of fex_rigid.h and of the tied interface
// of fex_tied.h, torch binding (module fex_rigid_cuda, built by crashproof/ext_build.py from this
// file, host C++ with the light torch headers, and the kernel unit fex_rigid_k.cu, nvcc -O3
// -std=c++17 -arch=sm_80, no torch headers, fex_rigid_launch.h). Functions as in
// fex_rigid_cpu.cpp; launches go to the current torch stream (no synchronisation).
// =======================================================================================
#define FEX_TORCH_LIGHT
#include "fex_rigid_bind.h"
#include "fex_tied_bind.h"
#include "fex_rbe3_bind.h"
#include "fex_rbe2_bind.h"
#include "fex_tie_penalty_bind.h"
#include "fex_rigid_launch.h"
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>

using Tensors = std::vector<torch::Tensor>;
// current torch CUDA stream
static cudaStream_t stream() { return c10::cuda::getCurrentCUDAStream().stream(); }

// Launch the velocity update of all bodies.
static void velocity(Tensors body, Tensors node, torch::Tensor dtv) {
    fexr::launch_velocity(fexr::make_body(body), fexr::make_nodes(node), dtv.data_ptr<double>(), stream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Launch the force sums F, Mc of all bodies.
static void collect(Tensors body, Tensors node) {
    fexr::launch_collect(fexr::make_body(body), fexr::make_nodes(node), stream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Launch the force sums and the acceleration update of all bodies.
static void acceleration(Tensors body, Tensors node, torch::Tensor dtv) {
    fexr::launch_acceleration(fexr::make_body(body), fexr::make_nodes(node), dtv.data_ptr<double>(), stream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Launch the reactions of all bodies.
static void reactions(Tensors body, Tensors node) {
    fexr::launch_reactions(fexr::make_body(body), fexr::make_nodes(node), stream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Launch the velocity update of the secondary nodes.
static void tie_velocity(Tensors tie, Tensors node, int64_t rotc, torch::Tensor dtv) {
    fext::launch_tie_velocity(fext::make_tie(tie, rotc), fext::make_tie_nodes(node), dtv.data_ptr<double>(),
                              stream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Launch the force transfer, the accelerations and the interface sums.
static void tie_acceleration(Tensors tie, Tensors node, int64_t rotc) {
    fext::launch_tie_acceleration(fext::make_tie(tie, rotc), fext::make_tie_nodes(node), stream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Launch the reactions at the main nodes and the impulses.
static void tie_reactions(Tensors tie, Tensors node, int64_t rotc, torch::Tensor dtv) {
    fext::launch_tie_reactions(fext::make_tie(tie, rotc), fext::make_tie_nodes(node), dtv.data_ptr<double>(),
                               stream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Launch the velocities of the reference nodes.
static void rbe3_velocity(Tensors group, Tensors node) {
    fexk::launch_rbe3_velocity(fexk::make_group(group), fexk::make_rbe3_nodes(node), stream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Launch the transfer of the forces and the fit of the accelerations.
static void rbe3_acceleration(Tensors group, Tensors node) {
    fexk::launch_rbe3_acceleration(fexk::make_group(group), fexk::make_rbe3_nodes(node), stream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Launch the fit of the accelerations.
static void rbe3_follow(Tensors group, Tensors node) {
    fexk::launch_rbe3_follow(fexk::make_group(group), fexk::make_rbe3_nodes(node), stream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Launch the reactions at prescribed independent nodes.
static void rbe3_reactions(Tensors group, Tensors node) {
    fexk::launch_rbe3_reactions(fexk::make_group(group), fexk::make_rbe3_nodes(node), stream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Launch the velocities of the dependent nodes of the RBE2.
static void rbe2_velocity(Tensors group, Tensors node, torch::Tensor dtv) {
    fexk::launch_rbe2_velocity(fexk::make_rbe2(group, node[11].numel()), fexk::make_rbe3_nodes(node), dtv.data_ptr<double>(), stream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Launch the force sums (or, with take, read the accelerations of the independent nodes), accelerations and kinetic energies of the RBE2.
static void rbe2_acceleration(Tensors group, Tensors node, torch::Tensor dtv, bool take) {
    fexk::launch_rbe2_acceleration(fexk::make_rbe2(group, node[11].numel()), fexk::make_rbe3_nodes(node), dtv.data_ptr<double>(), take,
                                   stream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Launch the reactions at the independent nodes of the RBE2.
static void rbe2_reactions(Tensors group, Tensors node) {
    fexk::launch_rbe2_reactions(fexk::make_rbe2(group, node[11].numel()), fexk::make_rbe3_nodes(node), stream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Launch the weight of the nodes.
static void weigh(torch::Tensor nodes, torch::Tensor F, torch::Tensor amp, torch::Tensor fext, int64_t dof) {
    fexw::launch_weigh(fexk::make_weight(nodes, F, amp, fext, dof), stream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

static void penalty_forces(Tensors block, Tensors node, double k, torch::Tensor dtv) {
    fexy::launch_penalty_forces(fexy::make_penalty(block, k), fexy::make_penalty_nodes(node), dtv.data_ptr<double>(), stream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

static void penalty_step(Tensors block, torch::Tensor mass, double k) {
    fexy::launch_penalty_step(fexy::make_penalty(block, k), fexk::ptr3<double>(mass, mass.numel(), "mass"), stream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Python module: the functions of fex_rigid_cpu.cpp.
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("rbe2_velocity", &rbe2_velocity);
    m.def("rbe2_acceleration", &rbe2_acceleration);
    m.def("rbe2_reactions", &rbe2_reactions);
    m.def("weigh", &weigh);
    m.def("penalty_forces", &penalty_forces);
    m.def("penalty_step", &penalty_step);
    m.def("rbe3_velocity", &rbe3_velocity);
    m.def("rbe3_acceleration", &rbe3_acceleration);
    m.def("rbe3_follow", &rbe3_follow);
    m.def("rbe3_reactions", &rbe3_reactions);
    m.def("tie_velocity", &tie_velocity);
    m.def("tie_acceleration", &tie_acceleration);
    m.def("tie_reactions", &tie_reactions);
    m.def("velocity", &velocity);
    m.def("acceleration", &acceleration);
    m.def("collect", &collect);
    m.def("reactions", &reactions);
}
