// =======================================================================================
// fex_shell_fi_s4.h: strains and forces of the kinematics 's4' of the fully integrated shell, for the lanes of a batch.
//
// Port of the torch reference (equations, sources and limits in its docstring):
//   crashproof/explicit/s4_kinematics.py   setup, forces
// Included by fex_shell_fi.h, which has the material points, resultants, energies and the drill penalty.
// F.s4 (ne, 44): inverse initial metric of the points 0-15, directors of the sides 16-27, their initial 28-31 and last 32-35 shear
// strain, stiffness 36-38, factors of the sides 39-42, rho 43. Only 16-27 and 32-35 are written.
// =======================================================================================

constexpr double S4_LATERAL = 0.29;                            // lateral strain of in-plane bending

// Point of the surface: axes e (bisectors of the diagonals in the tangent plane, normal), g the inverse of e_a . g_b,
// b the gradient of the hourglass mode along the axes of the centre, c and s cosine and sine of twice the angle to the material axes, j the area Jacobian.
template <class T> struct S4Point { T e[3][3], g[2][2], f[2][2], b[2], c, s, j; };
// What the strains leave for the forces.
template <class T> struct S4State { S4Point<T> p[5]; T G1[2], G2[2], t1, t2, z, rho, j0; };

// s4_point: geometry at (xi, eta) from the modes X of the positions.
// Notes: e1 along p |q| / |p| - q, p and q the diagonals without their normal parts.
// References: s4_kinematics.py, _point and _tangents (torch reference).
template <class T> FEX_HD inline void s4_point(const T X[4][3], double xi, double eta, S4Point<T>& p) {
    T g1[3], g2[3], a[3], b[3], *n = p.e[2], *e = p.e[0];
    for (int i = 0; i < 3; i++) { g1[i] = X[1][i] + eta * X[3][i]; g2[i] = X[2][i] + xi * X[3][i]; a[i] = X[1][i] + X[2][i]; b[i] = X[2][i] - X[1][i]; }
    cross(g1, g2, n);
    p.j = vsqrt(dot(n, n));
    const T ij = 1. / p.j;
    for (int i = 0; i < 3; i++) n[i] = n[i] * ij;
    const T an = dot(a, n), bn = dot(b, n);
    for (int i = 0; i < 3; i++) { a[i] = a[i] - an * n[i]; b[i] = b[i] - bn * n[i]; }
    const T r = vsqrt(dot(b, b) / dot(a, a));
    for (int i = 0; i < 3; i++) e[i] = a[i] * r - b[i];
    const T ie = 1. / vsqrt(dot(e, e));
    for (int i = 0; i < 3; i++) e[i] = e[i] * ie;
    cross(n, e, p.e[1]);
    for (int k = 0; k < 2; k++) { p.f[k][0] = dot(p.e[k], g1); p.f[k][1] = dot(p.e[k], g2); }
    p.g[0][0] = p.f[1][1] * ij; p.g[0][1] = T{} - p.f[0][1] * ij; p.g[1][0] = T{} - p.f[1][0] * ij; p.g[1][1] = p.f[0][0] * ij;   // j is the determinant of f
}

// s4_membrane: increment of the logarithmic strain (11, 22, 12 of the tensor) in the axes e, U the modes of the displacement increments.
// References: s4_kinematics.py, strain in forces (torch reference).
template <class T> FEX_HD inline void s4_membrane(const S4Point<T>& p, const T U[4][3], double xi, double eta, T E[3]) {
    T u1[3], u2[3], H[3][2];
    for (int i = 0; i < 3; i++) { u1[i] = U[1][i] + eta * U[3][i]; u2[i] = U[2][i] + xi * U[3][i]; }
    for (int a = 0; a < 3; a++) {
        const T q1 = dot(p.e[a], u1), q2 = dot(p.e[a], u2);
        for (int k = 0; k < 2; k++) H[a][k] = q1 * p.g[0][k] + q2 * p.g[1][k];
    }
    const T a = H[0][0] - 0.5 * (H[0][0] * H[0][0] + H[1][0] * H[1][0] + H[2][0] * H[2][0]);
    const T b = H[1][1] - 0.5 * (H[0][1] * H[0][1] + H[1][1] * H[1][1] + H[2][1] * H[2][1]);
    const T c = 0.5 * (H[0][1] + H[1][0]) - 0.5 * (H[0][0] * H[0][1] + H[1][0] * H[1][1] + H[2][0] * H[2][1]);
    E[0] = a + (a * a + c * c); E[1] = b + (b * b + c * c); E[2] = c + c * (a + b);
}

// s4_turn: components 11, 22, 12 of a symmetric tensor in axes turned by an angle, c and s the cosine and sine of its double.
// References: s4_kinematics.py, _turn (torch reference).
template <class T> FEX_HD inline void s4_turn(T a, T b, T t, T c, T s, T& x, T& y, T& z) {
    const T m = 0.5 * (a + b), r = 0.5 * (a - b), d = c * r + s * t;
    x = m + d; y = m - d; z = c * t - s * r;
}

// s4_strains: strain and curvature increments of the four points in their material axes (12: twice the tensor).
// Notes: X, U, W modes of the positions, displacement and rotation increments in element axes.
// References: s4_kinematics.py, forces (torch reference).
template <class T> FEX_HD inline void s4_strains(const T X[4][3], const T U[4][3], const T W[4][3], const double* s4, int nl, S4State<T>& Q, T de[5][3], T dk[5][3]) {
    const T *a = X[1], *b = X[2], *t = X[3];
    Q.j0 = a[0] * b[1] - a[1] * b[0]; Q.z = t[2]; Q.rho = fi_get<T>(s4 + 43, 44, nl);
    const T i0 = 1. / Q.j0;
    Q.G1[0] = b[1] * i0; Q.G1[1] = T{} - b[0] * i0; Q.G2[0] = T{} - a[1] * i0; Q.G2[1] = a[0] * i0;
    Q.t1 = Q.G1[0] * t[0] + Q.G1[1] * t[1]; Q.t2 = Q.G2[0] * t[0] + Q.G2[1] * t[1];
    s4_point(X, 0., 0., Q.p[4]);
    const S4Point<T>& pc = Q.p[4];
    T q[2], qe[2], b1[2], b2[2], Ec[3];
    for (int i = 0; i < 2; i++) q[i] = U[3][i] - Q.t1 * U[1][i] - Q.t2 * U[2][i] + Q.z * (Q.G1[i] * U[1][2] + Q.G2[i] * U[2][2]);   // nothing from a rigid rotation
    for (int i = 0; i < 2; i++) {
        qe[i] = pc.e[i][0] * q[0] + pc.e[i][1] * q[1];
        b1[i] = (pc.e[i][0] * Q.G1[0] + pc.e[i][1] * Q.G1[1]) * Q.j0;
        b2[i] = (pc.e[i][0] * Q.G2[0] + pc.e[i][1] * Q.G2[1]) * Q.j0;
    }
    s4_membrane(pc, U, 0., 0., Ec);
    for (int g = 0; g < 4; g++) {
        const double xi = fi_xi(g), eta = fi_eta(g);
        S4Point<T>& p = Q.p[g];
        s4_point(X, xi, eta, p);
        T E[3], M[4];
        s4_membrane(p, U, xi, eta, E);
        const T ij = 1. / p.j;
        for (int i = 0; i < 2; i++) p.b[i] = (eta * b1[i] + xi * b2[i]) * ij;
        const T u1 = qe[0] * p.b[0], u2 = qe[1] * p.b[1];
        const T e1 = E[0] + Q.rho * (u1 - S4_LATERAL * u2) - u1, e2 = E[1] + Q.rho * (u2 - S4_LATERAL * u1) - u2;
        T w1[3], w2[3];
        for (int i = 0; i < 3; i++) { w1[i] = W[1][i] + eta * W[3][i]; w2[i] = W[2][i] + xi * W[3][i]; }
        const T r11 = dot(p.e[1], w1), r12 = dot(p.e[1], w2), r21 = dot(p.e[0], w1), r22 = dot(p.e[0], w2);
        const T k11 = r11 * p.g[0][0] + r12 * p.g[1][0], k22 = T{} - (r21 * p.g[0][1] + r22 * p.g[1][1]);
        const T k12 = 0.5 * (r11 * p.g[0][1] + r12 * p.g[1][1] - (r21 * p.g[0][0] + r22 * p.g[1][0]));
        for (int i = 0; i < 4; i++) M[i] = fi_get<T>(s4 + 4 * g + i, 44, nl);
        const T cc = p.f[0][0] * M[0] + p.f[0][1] * M[2] + (p.f[1][0] * M[1] + p.f[1][1] * M[3]);
        const T ss = p.f[1][0] * M[0] + p.f[1][1] * M[2] - (p.f[0][0] * M[1] + p.f[0][1] * M[3]);
        const T c2 = cc * cc, s2 = ss * ss, ih = 1. / (c2 + s2);
        p.c = (c2 - s2) * ih; p.s = 2. * (cc * ss) * ih;
        s4_turn(e1, e2, Ec[2], p.c, p.s, de[g][0], de[g][1], de[g][2]);
        s4_turn(k11, k22, k12, p.c, p.s, dk[g][0], dk[g][1], dk[g][2]);
        de[g][2] = 2. * de[g][2]; dk[g][2] = 2. * dk[g][2];
    }
}

// s4_side_forces: forces P conjugate to the shear strains y of the sides; c1, c2, c3 stiffness, G factors of the sides, q the means over the element.
// References: s4_kinematics.py, _side_forces (torch reference).
template <class T> FEX_HD inline void s4_side_forces(T c1, T c2, T c3, const T G[4], const T y[4], T P[4], T q[2]) {
    const T m1 = 0.5 * (y[0] + y[1]), m2 = 0.5 * (y[2] + y[3]), ce = (c1 + c2) * (1. / 24.);
    q[0] = c1 * m1 + c3 * m2; q[1] = c3 * m1 + c2 * m2;
    const T hc = 0.001 * ce * (y[1] - y[0] - y[3] + y[2]), hb = ce * (G[0] * y[0] + G[1] * y[1] + (G[2] * y[2] + G[3] * y[3]));
    P[0] = 0.5 * q[0] - hc + hb * G[0]; P[1] = 0.5 * q[0] + hc + hb * G[1];
    P[2] = 0.5 * q[1] + hc + hb * G[2]; P[3] = 0.5 * q[1] - hc + hb * G[3];
}

// s4_shear: transverse shear in global axes. Updates the directors and shear strains of s4; returns twice the work, not reduced by the removal.
// Notes: xe positions, we rotation rates; d the directors, h half the sides, P their forces, q the means in the directions of the modes.
// References: s4_kinematics.py, forces (torch reference).
template <class T> FEX_HD inline T s4_shear(double* s4, int nl, const T xe[4][3], const T we[4][3], T j0, T t, T dt, T fa, T d[4][3], T h[4][3], T P[4], T q[2]) {
    constexpr int I[4] = {0, 3, 0, 1}, J[4] = {1, 2, 3, 2};
    T y[4], yo[4], G[4], Po[4], w = T{};
    const T f = 1. / (1. + 1e-4 * j0 / (t * t));               // slenderness, 0.25e-4 times the area
    for (int k = 0; k < 4; k++) {
        T r[3], a[3], b[3];
        for (int i = 0; i < 3; i++) {
            r[i] = 0.5 * dt * fa * (we[I[k]][i] + we[J[k]][i]);
            d[k][i] = fi_get<T>(s4 + 16 + 3 * k + i, 44, nl);
            h[k][i] = 0.5 * (xe[J[k]][i] - xe[I[k]][i]);
        }
        const T c = 0.5 * (1. + dot(r, r) * (1. / 12.));       // tangent of half the angle
        for (int i = 0; i < 3; i++) r[i] = c * r[i];
        cross(r, d[k], a); cross(r, a, b);
        const T m = 2. / (1. + dot(r, r));
        for (int i = 0; i < 3; i++) { d[k][i] = d[k][i] + m * (a[i] + b[i]); fi_put(s4 + 16 + 3 * k + i, 44, nl, d[k][i]); }
        yo[k] = fi_get<T>(s4 + 32 + k, 44, nl);
        y[k] = sel(fa > 0., dot(d[k], h[k]) - fi_get<T>(s4 + 28 + k, 44, nl), yo[k]);
        fi_put(s4 + 32 + k, 44, nl, y[k]);
        G[k] = fi_get<T>(s4 + 39 + k, 44, nl);
    }
    const T c1 = f * fi_get<T>(s4 + 36, 44, nl), c2 = f * fi_get<T>(s4 + 37, 44, nl), c3 = f * fi_get<T>(s4 + 38, 44, nl);
    s4_side_forces(c1, c2, c3, G, yo, Po, q);
    s4_side_forces(c1, c2, c3, G, y, P, q);
    for (int k = 0; k < 4; k++) w = w + (P[k] + Po[k]) * (y[k] - yo[k]);
    return w;
}

// s4_forces: forces and moments of the nodes in element axes from the resultants N, M of the points, the transpose of s4_strains.
// References: s4_kinematics.py, forces (torch reference).
template <class T> FEX_HD inline void s4_forces(const S4State<T>& Q, const T N[4][3], const T M[4][3], T fv[4][3], T mo[4][3]) {
    T FV[4][3], FW[4][3], n12 = T{}, fe[2] = {T{}, T{}};
    for (int a = 0; a < 4; a++) for (int i = 0; i < 3; i++) { FV[a][i] = T{}; FW[a][i] = T{}; }
    for (int g = 0; g < 4; g++) {
        const S4Point<T>& p = Q.p[g];
        const double xi = fi_xi(g), eta = fi_eta(g);
        T n1, n2, n3, m1, m2, m3;
        s4_turn(N[g][0], N[g][1], N[g][2], p.c, T{} - p.s, n1, n2, n3);
        s4_turn(M[g][0], M[g][1], M[g][2], p.c, T{} - p.s, m1, m2, m3);
        n1 = p.j * n1; n2 = p.j * n2; n12 = n12 + p.j * n3; m1 = p.j * m1; m2 = p.j * m2; m3 = p.j * m3;
        fe[0] = fe[0] + (Q.rho * (n1 - S4_LATERAL * n2) - n1) * p.b[0];
        fe[1] = fe[1] + (Q.rho * (n2 - S4_LATERAL * n1) - n2) * p.b[1];
        const T a1 = p.g[0][0] * n1, a2 = p.g[0][1] * n2, b1 = p.g[1][0] * n1, b2 = p.g[1][1] * n2;
        const T c2 = p.g[0][0] * m1 + p.g[0][1] * m3, c1 = p.g[0][0] * m3 + p.g[0][1] * m2, d2 = p.g[1][0] * m1 + p.g[1][1] * m3, d1 = p.g[1][0] * m3 + p.g[1][1] * m2;
        for (int i = 0; i < 3; i++) {
            const T x = a1 * p.e[0][i] + a2 * p.e[1][i], y = b1 * p.e[0][i] + b2 * p.e[1][i];
            const T v = c2 * p.e[1][i] - c1 * p.e[0][i], w = d2 * p.e[1][i] - d1 * p.e[0][i];
            FV[1][i] = FV[1][i] + x; FV[2][i] = FV[2][i] + y; FV[3][i] = FV[3][i] + (eta * x + xi * y);
            FW[1][i] = FW[1][i] + v; FW[2][i] = FW[2][i] + w; FW[3][i] = FW[3][i] + (eta * v + xi * w);
        }
    }
    const S4Point<T>& pc = Q.p[4];
    for (int i = 0; i < 3; i++) {                              // the shear of the centre
        FV[1][i] = FV[1][i] + n12 * (pc.g[0][0] * pc.e[1][i] + pc.g[0][1] * pc.e[0][i]);
        FV[2][i] = FV[2][i] + n12 * (pc.g[1][0] * pc.e[1][i] + pc.g[1][1] * pc.e[0][i]);
    }
    const T f[2] = {pc.e[0][0] * fe[0] + pc.e[1][0] * fe[1], pc.e[0][1] * fe[0] + pc.e[1][1] * fe[1]};
    for (int i = 0; i < 2; i++) { FV[1][i] = FV[1][i] - Q.t1 * f[i]; FV[2][i] = FV[2][i] - Q.t2 * f[i]; FV[3][i] = FV[3][i] + f[i]; }
    FV[1][2] = FV[1][2] + Q.z * (Q.G1[0] * f[0] + Q.G1[1] * f[1]);
    FV[2][2] = FV[2][2] + Q.z * (Q.G2[0] * f[0] + Q.G2[1] * f[1]);
    add_modes(FV, fv); add_modes(FW, mo);
}
