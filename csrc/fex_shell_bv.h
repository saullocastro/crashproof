// =======================================================================================
// fex_shell_bv.h: linear bulk viscosity of the shells with one point in the plane (kinds 0 to 2).
//
// Port of the torch reference (equations, evidence and references in its docstrings):
//   crashproof/explicit/shell_viscosity.py   viscous_lengths, viscous_resultants
// Included by fex_shell.h inside namespace fexs. The fully integrated shell has the same with lanes: fi_viscosity
// (fex_shell_fi_bv.h). Arrays of ShellArrays, null without viscosity:
//   kbv (ne, 2) constants of the membrane and of the bending part
//   qbv (ne, 2 P) viscous resultants of the last increment at the P points: P membrane, then P bending
//   evd (ne,) viscous energy, also part of eint
// =======================================================================================

// bulk_viscosity: viscous membrane force n and moment m (both to be added to the two direct resultants) of element e.
// Notes:
//   x, y nodal coordinates in the plane of the element, NN nodes; de, dk strain and curvature increments, zero for a deleted
//   element; to be called after resultants(), whose thickness and removal factor it takes. Books the work.
// References:
//   shell_viscosity.py, viscous_lengths and viscous_resultants (torch reference).
template <int NN>
FEX_HD inline void bulk_viscosity(const ShellArrays& S, int e, const double* x, const double* y, double A, double dt,
                                  const double* de, const double* dk, double& n, double& m) {
    const double Aa = fabs(A);
    double lm, lb;
    if (NN == 3) {
        const double a = sq(x[1] - x[0]) + sq(y[1] - y[0]), b = sq(x[2] - x[1]) + sq(y[2] - y[1]);
        const double c = sq(x[0] - x[2]) + sq(y[0] - y[2]);
        lm = Aa * sqrt(16. / 3. / (a + b + c));
        lb = sqrt(dmin(dmin(a, b), c));
    } else {
        const double r = sq(x[1] + x[2] - x[0] - x[3]) + sq(y[1] + y[2] - y[0] - y[3]);
        const double s = sq(x[2] + x[3] - x[0] - x[1]) + sq(y[2] + y[3] - y[0] - y[1]);
        lm = Aa * sqrt(2. / (sq(x[2] - x[0]) + sq(y[2] - y[0]) + (sq(x[3] - x[1]) + sq(y[3] - y[1]))));
        lb = 2. * Aa / sqrt(dmax(r, s));
    }
    const double c = dt > 0. ? sqrt(S.thk[e] / Aa) * S.off[e] / dt : 0.;
    const double tn = de[0] + de[1], tk = dk[0] + dk[1];
    n = S.kbv[2 * e] * c * lm * tn;
    m = S.kbv[2 * e + 1] * c * lb * tk;
    double* q = S.qbv + 2 * e;
    const double w = 0.5 * (q[0] + n) * (A * tn) + 0.5 * (q[1] + m) * (A * tk);
    q[0] = n; q[1] = m;
    S.evd[e] = S.evd[e] + w;
    S.eint[e] = S.eint[e] + w;
}
