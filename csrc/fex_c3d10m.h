// -----------------------------------------------------------------------------
// fex_c3d10m.h: geometry and hourglass control of C3D10M (PtParams.kind 3), for a double or a batch of them
// Notes:
//   Four hexahedral quarters with the mean gradient of their trilinear shape functions; the nodes of the quarters are corners, mid-edge nodes, the centres of the faces
//   x_F = 2/5 sum(mid-edge) - 1/15 sum(corners) and the internal node. The hourglass vectors and natural axes of the quarters are linear in the eleven nodes: table gt,
//   (4, 11) for the trilinear pattern, (4, 3, 11) for the axes. State per quarter in PtArrays.wk: force along the axes (3), their work (3), factor of the flow.
// References:
//   c3d10m.py (torch reference); Flanagan and Belytschko, Int. J. Numer. Methods Eng. 17(5), 679-706, 1981, eq. 79 (gradient vectors).
// -----------------------------------------------------------------------------
constexpr int QT_GT = 176, QT_HG = 28;

// qt_grad: V b (8, 3) of the mean gradient of a hexahedron with nodes y.
template <class T>
FEX_HD inline void qt_grad(const T* const y[8], T b[8][3]) {
    const int N[8][6] = {{1, 2, 3, 4, 5, 7}, {2, 3, 0, 5, 6, 4}, {3, 0, 1, 6, 7, 5}, {0, 1, 2, 7, 4, 6},
                         {7, 6, 5, 0, 3, 1}, {4, 7, 6, 1, 0, 2}, {5, 4, 7, 2, 1, 3}, {6, 5, 4, 3, 2, 0}};
    for (int i = 0; i < 3; i++) {
        const int j = (i + 1) % 3, k = (i + 2) % 3;
        for (int a = 0; a < 8; a++) {
            const int* n = N[a];
            const T z2 = y[n[0]][k], z3 = y[n[1]][k], z4 = y[n[2]][k], z5 = y[n[3]][k], z6 = y[n[4]][k], z8 = y[n[5]][k];
            b[a][i] = (y[n[0]][j] * ((z6 - z3) - (z4 - z5)) + y[n[1]][j] * (z2 - z4) + y[n[2]][j] * ((z3 - z8) - (z5 - z2)) + y[n[3]][j] * ((z8 - z6) - (z2 - z4))
                       + y[n[4]][j] * (z5 - z2) + y[n[5]][j] * (z4 - z5)) * (1. / 12.);
        }
    }
}

// qt_geo: gradient vectors P (4, 11, 3) and volumes W (4) of the quarters.
template <class T>
FEX_HD inline void qt_geo(const T x[11][3], T P[4][11][3], T W[4]) {
    const int Q[4][8] = {{0, 4, 13, 6, 7, 12, 14, 11}, {1, 5, 13, 4, 8, 10, 14, 12}, {2, 6, 13, 5, 9, 11, 14, 10}, {3, 8, 12, 7, 9, 10, 14, 11}};
    const int F[4][6] = {{1, 2, 3, 5, 9, 8}, {0, 2, 3, 6, 9, 7}, {0, 1, 3, 4, 8, 7}, {0, 1, 2, 4, 5, 6}};
    const double c = -1. / 15., m = 2. / 5.;
    T xf[4][3];
    for (int f = 0; f < 4; f++)
        for (int i = 0; i < 3; i++)
            xf[f][i] = c * (x[F[f][0]][i] + x[F[f][1]][i] + x[F[f][2]][i]) + m * (x[F[f][3]][i] + x[F[f][4]][i] + x[F[f][5]][i]);
    for (int q = 0; q < 4; q++) {
        const T* y[8];
        T b[8][3];
        for (int a = 0; a < 8; a++) y[a] = Q[q][a] < 10 ? x[Q[q][a]] : (Q[q][a] == 14 ? x[10] : xf[Q[q][a] - 10]);
        qt_grad<T>(y, b);
        T s = 0. * x[0][0];
        for (int a = 0; a < 11; a++) for (int i = 0; i < 3; i++) P[q][a][i] = 0. * x[0][0];
        for (int a = 0; a < 8; a++) {
            const int n = Q[q][a];
            for (int i = 0; i < 3; i++) s = s + b[a][i] * y[a][i];
            if (n < 10 || n == 14) for (int i = 0; i < 3; i++) P[q][n == 14 ? 10 : n][i] = P[q][n == 14 ? 10 : n][i] + b[a][i];
            else for (int k = 0; k < 6; k++) for (int i = 0; i < 3; i++) P[q][F[n - 10][k]][i] = P[q][F[n - 10][k]][i] + (k < 3 ? c : m) * b[a][i];
        }
        W[q] = s * (1. / 3.);
    }
}

// qt_hourglass: hourglass force of quarter q, added to f; returns its work.
// Parameters: gt table, x positions, v velocities, P gradient vectors and W volume of the quarter, k = phi G / 216, lim energy of round-off, st state (force, work).
template <class T>
FEX_HD inline T qt_hourglass(const double* gt, int q, const T x[11][3], const T v[11][3], const T P[11][3], T W, T k, T lim, T dt, T* st, T f[11][3]) {
    const double *h = gt + 11 * q, *nat = gt + 44 + 33 * q;
    T s[3], g[3][3], y[11], a2[3], w[3], sum = 0. * W;
    for (int i = 0; i < 3; i++) {
        s[i] = h[0] * x[0][i];
        for (int a = 1; a < 11; a++) s[i] = s[i] + h[a] * x[a][i];
        for (int j = 0; j < 3; j++) {
            g[j][i] = nat[11 * j] * x[0][i];
            for (int a = 1; a < 11; a++) g[j][i] = g[j][i] + nat[11 * j + a] * x[a][i];
        }
        s[i] = s[i] / W;
        w[i] = sum;
    }
    for (int a = 0; a < 11; a++) {
        y[a] = h[a] - (s[0] * P[a][0] + s[1] * P[a][1] + s[2] * P[a][2]);
        for (int i = 0; i < 3; i++) w[i] = w[i] + y[a] * v[a][i];
    }
    for (int j = 0; j < 3; j++) a2[j] = g[j][0] * g[j][0] + g[j][1] * g[j][1] + g[j][2] * g[j][2];
    for (int j = 0; j < 3; j++) {
        const T r = 1. / vsqrt(a2[j]), p = dt * r * (g[j][0] * w[0] + g[j][1] * w[1] + g[j][2] * w[2]), q0 = st[j];
        T q1 = q0 + k * W / (a2[(j + 1) % 3] + a2[(j + 2) % 3]) * p;
        hh_work<T>(q0, q1, p, lim, st[3 + j]);
        st[j] = q1;
        sum = sum + 0.5 * (q0 + q1) * p;
        for (int a = 0; a < 11; a++) for (int i = 0; i < 3; i++) f[a][i] = f[a][i] + r * q1 * y[a] * g[j][i];
    }
    return sum;
}
