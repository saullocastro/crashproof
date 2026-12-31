// =======================================================================================
// fex_rigid_cpu.cpp: CPU build of the rigid-body updates of fex_rigid.h (module fex_rigid_cpu,
// built by crashproof/ext_build.py: g++ -O3 -std=c++17, light torch headers). Functions (tensor lists in
// fex_rigid_bind.h):
//   velocity(body, node, dtv)       update_velocity of all bodies (master and slave velocities)
//   acceleration(body, node, dtv)   force sums, accelerations, reactions, kinetic energy
//   collect(body, node)             force sums F, Mc only
//   reactions(body, node)           reactions into the solver's rf, rm
// The sums run over the nodes of each body in their order (master first).
// Tied interface (fex_tied.h, tensor lists in fex_tied_bind.h), one interface per call:
//   tie_velocity(tie, node, rotc, dtv)      velocities of the secondary nodes
//   tie_acceleration(tie, node, rotc)       transferred forces, main and secondary accelerations
//   tie_turn(tie, node, dt, next), tie_bend(tie, node)   arms of a pin at the face of the main shell (TiedType2, face)
//   tie_follow(tie, node, rotc)             accelerations of the secondary nodes again, after those of the main nodes changed
//   tie_reactions(tie, node, rotc, dtv)     reactions at prescribed main dofs, impulses
// The interface sums run over the secondary nodes in their order.
// =======================================================================================
#define FEX_TORCH_LIGHT
#include "fex_rigid_bind.h"
#include "fex_tied_bind.h"

// rigid_velocity_body and rigid_velocity_node for all bodies.
static void velocity(std::vector<torch::Tensor> body, std::vector<torch::Tensor> node, torch::Tensor dtv) {
    fexr::RigidArrays B = fexr::make_body(body);
    fexr::NodeArrays N = fexr::make_nodes(node);
    const double* d = dtv.data_ptr<double>();
    for (int b = 0; b < B.nb; b++) {
        fexr::rigid_velocity_body(B, N, b, d[0], d[1]);
        for (int k = B.nptr[b] + 1; k < B.nptr[b + 1]; k++) fexr::rigid_velocity_node(B, N, b, k, d[0]);
    }
}

// Force F and moment Mc of every body: sums of rigid_force_terms, master first.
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

// F and Mc only.
static void collect(std::vector<torch::Tensor> body, std::vector<torch::Tensor> node) {
    sums(fexr::make_body(body), fexr::make_nodes(node));
}

// Force sums, then rigid_acceleration_body and rigid_acceleration_node for all bodies.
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

// rigid_reaction_node for all nodes of all bodies.
static void reactions(std::vector<torch::Tensor> body, std::vector<torch::Tensor> node) {
    fexr::RigidArrays B = fexr::make_body(body);
    fexr::NodeArrays N = fexr::make_nodes(node);
    for (int b = 0; b < B.nb; b++)
        for (int k = B.nptr[b]; k < B.nptr[b + 1]; k++) fexr::rigid_reaction_node(B, N, b, k);
}

// tie_velocity_node for all secondary nodes. The loops of a tie write only to the node of the loop index, so the
// result does not depend on the number of threads; very small interfaces run on one.
constexpr int TIE_PAR = 48;       // fewer nodes: one thread. A node takes 0.1 us and more, a parallel region 2 us
static void tie_velocity(std::vector<torch::Tensor> tie, std::vector<torch::Tensor> node, int64_t rotc,
                         torch::Tensor dtv) {
    fext::TieArrays T = fext::make_tie(tie, rotc);
    fext::TieNodes N = fext::make_tie_nodes(node);
    double dt = dtv.data_ptr<double>()[0];
#pragma omp parallel for schedule(static) if (T.ns > TIE_PAR)
    for (int i = 0; i < T.ns; i++) fext::tie_velocity_node(T, N, i, dt);
}

// The three passes tie_force_node, tie_main_node and tie_accel_node, then the interface sums. The sums run over blocks of fixed size
// that are added in their order, so they do not depend on the number of threads either.
static void tie_acceleration(std::vector<torch::Tensor> tie, std::vector<torch::Tensor> node, int64_t rotc) {
    fext::TieArrays T = fext::make_tie(tie, rotc);
    fext::TieNodes N = fext::make_tie_nodes(node);
    constexpr int B = 512;
    const int nb = (T.ns + B - 1) / B;
    std::vector<double> part(9 * (size_t)nb, 0.);
#pragma omp parallel if (T.ns > TIE_PAR)
    {
#pragma omp for schedule(static)
        for (int b = 0; b < nb; b++) {
            double s[9] = {0., 0., 0., 0., 0., 0., 0., 0., 0.};
            for (int i = b * B; i < T.ns && i < (b + 1) * B; i++) {
                fext::tie_force_node(T, N, i);
                for (int c = 0; c < 3; c++) s[c] += T.fsec[3 * i + c];
                for (int c = 0; c < 6; c++) s[3 + c] += T.fnft[6 * i + c];
            }
            for (int c = 0; c < 9; c++) part[9 * (size_t)b + c] = s[c];
        }
#pragma omp for schedule(static)
        for (int q = 0; q < T.nq; q++) fext::tie_main_node(T, N, q);
#pragma omp for schedule(static)
        for (int i = 0; i < T.ns; i++) fext::tie_accel_node(T, N, i);
    }
    double s[9] = {0., 0., 0., 0., 0., 0., 0., 0., 0.};
    for (int b = 0; b < nb; b++)
        for (int c = 0; c < 9; c++) s[c] += part[9 * (size_t)b + c];
    for (int c = 0; c < 9; c++) T.sums[c] = s[c];
}

// tie_turn_arm for all secondary nodes; next: (ns, 3) arms at the end of the increment
static void tie_turn(std::vector<torch::Tensor> tie, std::vector<torch::Tensor> node, double dt, torch::Tensor next) {
    fext::TieArrays T = fext::make_tie(tie, 0);
    fext::TieNodes N = fext::make_tie_nodes(node);
    TORCH_CHECK(T.arm && next.is_contiguous() && next.numel() == 3 * (int64_t)T.ns, "fex_tied: arms");
    double* r = next.data_ptr<double>();
#pragma omp parallel for schedule(static) if (T.ns > TIE_PAR)
    for (int i = 0; i < T.ns; i++) fext::tie_turn_arm(T, N, i, dt, r + 3 * i);
}

// tie_bend for all secondary nodes
static void tie_bends(std::vector<torch::Tensor> tie, std::vector<torch::Tensor> node) {
    fext::TieArrays T = fext::make_tie(tie, 0);
    fext::TieNodes N = fext::make_tie_nodes(node);
    TORCH_CHECK(T.arm && T.Ir && N.wd, "fex_tied: arms");
#pragma omp parallel for schedule(static) if (T.ns > TIE_PAR)
    for (int i = 0; i < T.ns; i++) fext::tie_bend(T, N, i);
}

// tie_accel_node for all secondary nodes with the offsets of the present geometry.
static void tie_follow(std::vector<torch::Tensor> tie, std::vector<torch::Tensor> node, int64_t rotc) {
    fext::TieArrays T = fext::make_tie(tie, rotc);
    fext::TieNodes N = fext::make_tie_nodes(node);
#pragma omp parallel for schedule(static) if (T.ns > TIE_PAR)
    for (int i = 0; i < T.ns; i++) {
        if (T.rotc) fext::tie_offset(T, N, i, T.dsec + 3 * i);
        fext::tie_accel_node(T, N, i);
    }
}

// tie_reaction_node for all main nodes; the impulses grow by the interface sums times dt.
static void tie_reactions(std::vector<torch::Tensor> tie, std::vector<torch::Tensor> node, int64_t rotc,
                          torch::Tensor dtv) {
    fext::TieArrays T = fext::make_tie(tie, rotc);
    fext::TieNodes N = fext::make_tie_nodes(node);
#pragma omp parallel for schedule(static) if (T.nq > TIE_PAR)
    for (int q = 0; q < T.nq; q++) fext::tie_reaction_node(T, N, q);
    double dt = dtv.data_ptr<double>()[0];
    for (int c = 0; c < 6; c++) T.impulse[c] = T.impulse[c] + T.sums[3 + c] * dt;
}

// Python module: the functions listed at the top of the file.
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("tie_velocity", &tie_velocity);
    m.def("tie_acceleration", &tie_acceleration);
    m.def("tie_follow", &tie_follow);
    m.def("tie_turn", &tie_turn);
    m.def("tie_bend", &tie_bends);
    m.def("tie_reactions", &tie_reactions);
    m.def("velocity", &velocity);
    m.def("acceleration", &acceleration);
    m.def("collect", &collect);
    m.def("reactions", &reactions);
}
