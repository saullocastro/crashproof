// =======================================================================================
// fex_shell_fi_bv.h: linear bulk viscosity of the fully integrated shell (P.kind 3), for one element or for the lanes of a vector.
//
// Port of the torch reference (equations, evidence and references in its docstrings):
//   crashproof/explicit/shell_viscosity.py   viscous_lengths, viscous_resultants
// Included by fex_shell_fi.h inside its namespace. Arrays: see fex_shell_bv.h, P = 4.
// =======================================================================================

// fi_viscosity: adds the viscous membrane force and moment of the four Gauss points to the resultants Nm, Mm; returns the work.
// Notes:
//   x nodal positions in the element axes, p the Gauss points, A their area, de and dk the increments, zero for a deleted element; to be called
//   after the update of the thickness and of the removal factor. evd is updated here, eint by the caller. vary: factor
//   of the variation over the element, 0.71^2 (S4_VARIATION), 1 for the kinematics 's4', whose strains have it.
// References:
//   shell_viscosity.py, viscous_lengths and viscous_resultants (torch reference).
template <class T>
FEX_HD inline T fi_viscosity(const ShellArrays& S, int e, int nl, const T x[4][3], const FiPoint<T>* p, T A, T dt,
                             const T de[5][3], const T dk[5][3], T Nm[4][3], T Mm[4][3], double vary) {
    const T Aa = vabs(A);
    const T rx = x[1][0] + x[2][0] - x[0][0] - x[3][0], ry = x[1][1] + x[2][1] - x[0][1] - x[3][1];
    const T sx = x[2][0] + x[3][0] - x[0][0] - x[1][0], sy = x[2][1] + x[3][1] - x[0][1] - x[1][1];
    const T ax = x[2][0] - x[0][0], ay = x[2][1] - x[0][1], bx = x[3][0] - x[1][0], by = x[3][1] - x[1][1];
    const T lm = Aa * vsqrt(2. / (ax * ax + ay * ay + (bx * bx + by * by)));
    const T lb = 2. * Aa / vsqrt(vmax(rx * rx + ry * ry, sx * sx + sy * sy));
    const T c = sel(dt > 0., vsqrt(fi_get<T>(S.thk + e, 1, nl) / Aa) * fi_get<T>(S.off + e, 1, nl) / dt, T{});
    const T cn = fi_get<T>(S.kbv + 2L * e, 2, nl) * c * lm, cm = fi_get<T>(S.kbv + 2L * e + 1, 2, nl) * c * lb;
    T mean = T{}, w = T{};
    for (int g = 0; g < 4; g++) mean = mean + p[g].j * (de[g][0] + de[g][1]);
    mean = mean / A;
    for (int g = 0; g < 4; g++) {
        const T tn = de[g][0] + de[g][1], tk = dk[g][0] + dk[g][1];
        const T n = cn * (mean + vary * (tn - mean)), m = cm * tk;
        double *qn = S.qbv + 8L * e + g, *qm = S.qbv + 8L * e + 4 + g;
        w = w + p[g].j * (0.5 * (fi_get<T>(qn, 8, nl) + n) * tn + 0.5 * (fi_get<T>(qm, 8, nl) + m) * tk);
        fi_put(qn, 8, nl, n);
        fi_put(qm, 8, nl, m);
        Nm[g][0] = Nm[g][0] + n; Nm[g][1] = Nm[g][1] + n;
        Mm[g][0] = Mm[g][0] + m; Mm[g][1] = Mm[g][1] + m;
    }
    fi_put(S.evd + e, 1, nl, fi_get<T>(S.evd + e, 1, nl) + w);
    return w;
}
