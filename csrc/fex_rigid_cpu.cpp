// =======================================================================================
// fex_rigid_cpu.cpp: CPU build of the rigid-body updates of fex_rigid.h (module fex_rigid_cpu,
// built by crashproof/explicit/fused_rigid.py: g++ -O3 -std=c++17). Functions (tensor lists in
// fex_rigid_bind.h):
//   velocity(body, node, dtv)       update_velocity of all bodies (master and slave velocities)
//   acceleration(body, node, dtv)   force sums, accelerations, reactions, kinetic energy
//   collect(body, node)             force sums F, Mc only
//   reactions(body, node)           reactions into the solver's rf, rm
// The sums run over the nodes of each body in their order (master first).
// =======================================================================================
#include "fex_rigid_bind.h"

static void velocity(std::vector<torch::Tensor> body, std::vector<torch::Tensor> node, torch::Tensor dtv) {
    fexr::RigidArrays B = fexr::make_body(body);
    fexr::NodeArrays N = fexr::make_nodes(node);
    const double* d = dtv.data_ptr<double>();
    for (int b = 0; b < B.nb; b++) {
        fexr::rigid_velocity_body(B, N, b, d[0], d[1]);
        for (int k = B.nptr[b] + 1; k < B.nptr[b + 1]; k++) fexr::rigid_velocity_node(B, N, b, k, d[0]);
    }
}

static void sums(const fexr::RigidArrays& B, const fexr::NodeArrays& N) {
    for (int b = 0; b < B.nb; b++) {
        double F[3] = {0., 0., 0.}, C[3] = {0., 0., 0.}, O[3] = {0., 0., 0.};
        for (int k = B.nptr[b]; k < B.nptr[b + 1]; k++) {
            double f[3], rf[3], mo[3];
            fexr::rigid_force_terms(B, N, b, k, f, rf, mo);
            for (int i = 0; i < 3; i++) {
                F[i] += f[i];
                C[i] += rf[i];
                O[i] += mo[i];
            }
        }
        for (int i = 0; i < 3; i++) {
            B.F[3 * b + i] = F[i];
            B.Mc[3 * b + i] = C[i] + O[i];
        }
    }
}

static void collect(std::vector<torch::Tensor> body, std::vector<torch::Tensor> node) {
    sums(fexr::make_body(body), fexr::make_nodes(node));
}

static void acceleration(std::vector<torch::Tensor> body, std::vector<torch::Tensor> node, torch::Tensor dtv) {
    fexr::RigidArrays B = fexr::make_body(body);
    fexr::NodeArrays N = fexr::make_nodes(node);
    const double* d = dtv.data_ptr<double>();
    sums(B, N);
    for (int b = 0; b < B.nb; b++) {
        fexr::rigid_acceleration_body(B, N, b, d[0]);
        for (int k = B.nptr[b] + 1; k < B.nptr[b + 1]; k++) fexr::rigid_acceleration_node(B, N, b, k);
    }
}

static void reactions(std::vector<torch::Tensor> body, std::vector<torch::Tensor> node) {
    fexr::RigidArrays B = fexr::make_body(body);
    fexr::NodeArrays N = fexr::make_nodes(node);
    for (int b = 0; b < B.nb; b++)
        for (int k = B.nptr[b]; k < B.nptr[b + 1]; k++) fexr::rigid_reaction_node(B, N, b, k);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("velocity", &velocity);
    m.def("acceleration", &acceleration);
    m.def("collect", &collect);
    m.def("reactions", &reactions);
}
