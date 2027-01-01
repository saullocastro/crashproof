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
// Couplings (fex_rbe3.h, tensor lists in fex_rbe3_bind.h), all couplings of a group per call:
//   rbe3_velocity(group, node)       velocities of the reference nodes
//   rbe3_acceleration(group, node)   forces to the independent nodes, their accelerations, fit at the reference nodes
//   rbe3_follow(group, node)         that fit alone, after a hook changed the accelerations
//   rbe3_reactions(group, node)      reactions at prescribed independent nodes
// Rigid elements RBE2 (fex_rbe2.h, tensor lists in fex_rbe2_bind.h), all elements of a group per call:
//   rbe2_velocity(group, node, dt)             velocities of the dependent nodes
//   rbe2_acceleration(group, node, dt, take)   force sums, accelerations, kinetic energy; take: the accelerations of the independent
//                                              nodes are given, after a hook changed them
//   rbe2_reactions(group, node)                reactions at the independent nodes
// Weight of the nodes (fex_gravity.h): weigh(nodes, F, amp, fext, dof)
// Penalty ties (fex_tie_penalty.h, tensor lists in fex_tie_penalty_bind.h), one block per call:
//   penalty_forces(block, node, k, dtv)   state of the springs, their forces and moments into fint and mint
//   penalty_step(block, mass, k)          time steps of the springs
// =======================================================================================
#define FEX_TORCH_LIGHT
#include "fex_rigid_bind.h"
#include "fex_tied_bind.h"
#include "fex_rbe3_bind.h"
#include "fex_rbe2_bind.h"
#include "fex_tie_penalty_bind.h"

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

// Entries of the couplings below which their loops run on one thread. The loops run over whole couplings or nodes, so the results do
// not depend on the number of threads.
constexpr int RBE3_PAR = 1000;

// Motion of the reference node of coupling c that fits the rows t, q of the nodes (or, with rows, of the entries).
static void rbe3_fit(const fexk::Rbe3Arrays& R, const fexk::Rbe3Nodes& N, int c, bool geometry, const double* t, const double* q,
                     bool rows, double* to, double* qo) {
    double g[fexk::NGEO] = {0.}, s[fexk::NFIT] = {0.}, r[3];
    for (int e = R.ptr[c]; e < R.ptr[c + 1]; e++) {
        const int64_t n = rows ? 6 * (int64_t)e : 3 * (int64_t)R.nodes[e];
        fexk::arm(N.X0, N.u, R.nodes[e], R.ref[c], r);
        if (geometry) fexk::geo_terms(R, e, r, g);
        fexk::fit_terms(R, e, r, t + n, q + n, s);
    }
    if (geometry) fexk::close_geometry(R, c, g);
    fexk::solve_fit(R, c, s, to, qo);
}

static void rbe3_velocity(std::vector<torch::Tensor> group, std::vector<torch::Tensor> node) {
    const fexk::Rbe3Arrays R = fexk::make_group(group);
    const fexk::Rbe3Nodes N = fexk::make_rbe3_nodes(node);
#pragma omp parallel for schedule(static) if (R.ne > RBE3_PAR)
    for (int c = 0; c < R.nc; c++) rbe3_fit(R, N, c, true, N.v, N.w, false, N.v, N.w);
}

static void rbe3_acceleration(std::vector<torch::Tensor> group, std::vector<torch::Tensor> node) {
    const fexk::Rbe3Arrays R = fexk::make_group(group);
    const fexk::Rbe3Nodes N = fexk::make_rbe3_nodes(node);
#pragma omp parallel if (R.ne > RBE3_PAR)
    {
#pragma omp for schedule(static)
        for (int c = 0; c < R.nc; c++) {
            double g[fexk::NGEO] = {0.}, h[6], r[3];
            for (int e = R.ptr[c]; e < R.ptr[c + 1]; e++) {
                fexk::arm(N.X0, N.u, R.nodes[e], R.ref[c], r);
                fexk::geo_terms(R, e, r, g);
            }
            fexk::close_geometry(R, c, g);
            fexk::solve_force(R, N, c, h);
            for (int e = R.ptr[c]; e < R.ptr[c + 1]; e++) {
                fexk::arm(N.X0, N.u, R.nodes[e], R.ref[c], r);
                fexk::spread(R, c, e, r, h);
            }
        }
#pragma omp for schedule(static)
        for (int j = 0; j < R.nu; j++) fexk::add_node(R, N, j);
#pragma omp for schedule(static)
        for (int c = 0; c < R.nc; c++) rbe3_fit(R, N, c, false, R.acc, R.acc + 3, true, N.a, N.wd);
    }
}

static void rbe3_follow(std::vector<torch::Tensor> group, std::vector<torch::Tensor> node) {
    const fexk::Rbe3Arrays R = fexk::make_group(group);
    const fexk::Rbe3Nodes N = fexk::make_rbe3_nodes(node);
#pragma omp parallel for schedule(static) if (R.ne > RBE3_PAR)
    for (int c = 0; c < R.nc; c++) rbe3_fit(R, N, c, false, N.a, N.wd, false, N.a, N.wd);
}

static void rbe3_reactions(std::vector<torch::Tensor> group, std::vector<torch::Tensor> node) {
    const fexk::Rbe3Arrays R = fexk::make_group(group);
    const fexk::Rbe3Nodes N = fexk::make_rbe3_nodes(node);
#pragma omp parallel for schedule(static) if (R.ne > RBE3_PAR)
    for (int j = 0; j < R.nu; j++) fexk::react_node(R, N, j);
}

static void rbe2_velocity(std::vector<torch::Tensor> group, std::vector<torch::Tensor> node, torch::Tensor dtv) {
    const fexk::Rbe3Nodes N = fexk::make_rbe3_nodes(node);
    const fexk::Rbe2Arrays R = fexk::make_rbe2(group, node[11].numel());
    const double dt = dtv.data_ptr<double>()[0];
#pragma omp parallel for schedule(static) if (R.ne > RBE3_PAR)
    for (int c = 0; c < R.nc; c++)
        for (int e = R.ptr[c]; e < R.ptr[c + 1]; e++) fexk::rbe2_velocity_node(R, N, c, e, dt);
}

static void rbe2_acceleration(std::vector<torch::Tensor> group, std::vector<torch::Tensor> node, torch::Tensor dtv, bool take) {
    const fexk::Rbe3Nodes N = fexk::make_rbe3_nodes(node);
    const fexk::Rbe2Arrays R = fexk::make_rbe2(group, node[11].numel());
    const double dt = dtv.data_ptr<double>()[0];
#pragma omp parallel for schedule(static) if (R.ne > RBE3_PAR)
    for (int c = 0; c < R.nc; c++) {
        if (take) fexk::rbe2_take(R, N, c);
        else {
            double s[6] = {0., 0., 0., 0., 0., 0.};
            for (int e = R.ptr[c]; e < R.ptr[c + 1]; e++) fexk::rbe2_force_terms(R, N, c, e, s);
            fexk::rbe2_body(R, N, c, s);
        }
        double ke = 0.;
        for (int e = R.ptr[c]; e < R.ptr[c + 1]; e++) ke += fexk::rbe2_accel_node(R, N, c, e, dt);
        R.ke[c] = fexk::rbe2_master(R, N, c, dt) + ke;
    }
}

static void rbe2_reactions(std::vector<torch::Tensor> group, std::vector<torch::Tensor> node) {
    const fexk::Rbe3Nodes N = fexk::make_rbe3_nodes(node);
    const fexk::Rbe2Arrays R = fexk::make_rbe2(group, node[11].numel());
    for (int c = 0; c < R.nc; c++) fexk::rbe2_react(R, N, c);
}

// Nodes below which the loop over the weights runs on one thread.
constexpr int WEIGHT_PAR = 20000;

static void weigh(torch::Tensor nodes, torch::Tensor F, torch::Tensor amp, torch::Tensor fext, int64_t dof) {
    const fexw::WeightArrays W = fexk::make_weight(nodes, F, amp, fext, dof);
#pragma omp parallel for schedule(static) if (W.n > WEIGHT_PAR)
    for (int k = 0; k < W.n; k++) fexw::weigh_node(W, k);
}

// penalty_spring for all springs, then penalty_node for all their nodes.
static void penalty_forces(std::vector<torch::Tensor> block, std::vector<torch::Tensor> node, double k, torch::Tensor dtv) {
    const fexy::PenaltyArrays P = fexy::make_penalty(block, k);
    const fexy::PenaltyNodes N = fexy::make_penalty_nodes(node);
    const double dt = dtv.data_ptr<double>()[0];
#pragma omp parallel if (P.ns > TIE_PAR)
    {
#pragma omp for schedule(static)
        for (int i = 0; i < P.ns; i++) fexy::penalty_spring(P, N, i, dt);
#pragma omp for schedule(static)
        for (int q = 0; q < P.nu; q++) fexy::penalty_node(P, N, q);
    }
}

// penalty_dt for all springs.
static void penalty_step(std::vector<torch::Tensor> block, torch::Tensor mass, double k) {
    const fexy::PenaltyArrays P = fexy::make_penalty(block, k);
    const double* m = fexk::ptr3<double>(mass, mass.numel(), "mass");
#pragma omp parallel for schedule(static) if (P.ns > TIE_PAR)
    for (int i = 0; i < P.ns; i++) fexy::penalty_dt(P, m, i);
}

// Python module: the functions listed at the top of the file.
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
    m.def("tie_follow", &tie_follow);
    m.def("tie_turn", &tie_turn);
    m.def("tie_bend", &tie_bends);
    m.def("tie_reactions", &tie_reactions);
    m.def("velocity", &velocity);
    m.def("acceleration", &acceleration);
    m.def("collect", &collect);
    m.def("reactions", &reactions);
}
