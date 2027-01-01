// =======================================================================================
// fex_shell_hg.h: hourglass control and transverse shear of S4R of Abaqus/Explicit, for the one-point shell (kind 0).
//
// Port of the torch reference (equations, evidence and references in its docstrings):
//   crashproof/explicit/s4r_hourglass.py   side_shear, centre_shear, shear_forces, hourglass
// Included by fex_shell.h inside namespace fexs. Arrays of ShellArrays, null for the other controls:
//   khg (ne, 7)   stiffness of the patterns, of the butterfly, square root of the slenderness factor, weights of the four sides
//   hga (ne, 10)  forces: the part that stays (4), butterfly, crop circle, the part that relaxes (4)
// =======================================================================================

// S4rSides: half the vectors of the sides; along xi 1-2 and 4-3, along eta 2-3 and 1-4.
struct S4rSides { double tx[4], ty[4]; };

// s4r_sides: half the vectors of the sides.
// Notes: xl, yl coordinates of the nodes in element axes.
// References: s4r_hourglass.py, side_shear (torch reference).
FEX_HD inline void s4r_sides(const double* xl, const double* yl, S4rSides& t) {
    const int I[4] = {0, 3, 1, 0}, J[4] = {1, 2, 2, 3};
    for (int k = 0; k < 4; k++) { t.tx[k] = 0.5 * (xl[J[k]] - xl[I[k]]); t.ty[k] = 0.5 * (yl[J[k]] - yl[I[k]]); }
}

// s4r_side_shear: covariant transverse shear rates g at the middle of the sides.
// Notes: g = (vz_J - vz_I) / 2 + [tx (wy_I + wy_J) - ty (wx_I + wx_J)] / 2.
// References: s4r_hourglass.py, side_shear (torch reference).
FEX_HD inline void s4r_side_shear(const S4rSides& t, const double* vz, const double* wx, const double* wy, double* g) {
    const int I[4] = {0, 3, 1, 0}, J[4] = {1, 2, 2, 3};
    for (int k = 0; k < 4; k++)
        g[k] = 0.5 * (vz[J[k]] - vz[I[k]]) + 0.5 * (t.tx[k] * (wy[I[k]] + wy[J[k]]) - t.ty[k] * (wx[I[k]] + wx[J[k]]));
}

// s4r_nodal: transpose of s4r_side_shear; adds the nodal forces and moments of the forces f on the side shears.
// Notes: none.
// References: s4r_hourglass.py, _nodal (torch reference).
FEX_HD inline void s4r_nodal(const S4rSides& t, const double* f, double* fz, double* mx, double* my) {
    const int I[4] = {0, 3, 1, 0}, J[4] = {1, 2, 2, 3};
    for (int k = 0; k < 4; k++) {
        const double h = 0.5 * f[k];
        const int i = I[k], j = J[k];
        fz[j] = fz[j] + h; fz[i] = fz[i] - h;
        my[i] = my[i] + h * t.tx[k]; my[j] = my[j] + h * t.tx[k];
        mx[i] = mx[i] - h * t.ty[k]; mx[j] = mx[j] - h * t.ty[k];
    }
}

// s4r_base: half the contravariant base vectors at the centre, c = (G^xi_x, G^xi_y, G^eta_x, G^eta_y) / 2.
// Notes: none.
// References: s4r_hourglass.py, _contravariant (torch reference).
FEX_HD inline void s4r_base(const S4rSides& t, double* c) {
    const double ax = 0.5 * (t.tx[0] + t.tx[1]), ay = 0.5 * (t.ty[0] + t.ty[1]), bx = 0.5 * (t.tx[2] + t.tx[3]), by = 0.5 * (t.ty[2] + t.ty[3]);
    const double d = 0.5 / (ax * by - ay * bx);
    c[0] = by * d; c[1] = -bx * d; c[2] = -ay * d; c[3] = ax * d;
}

// s4r_centre_shear: transverse shear rates of the centre times the root r of the slenderness factor.
// Notes: the mean of the two opposite sides in each direction.
// References: s4r_hourglass.py, centre_shear (torch reference).
FEX_HD inline void s4r_centre_shear(const double* xl, const double* yl, const double* vz, const double* wx, const double* wy, double r, double& gxz,
                                    double& gyz) {
    S4rSides t;
    double g[4], c[4];
    s4r_sides(xl, yl, t);
    s4r_side_shear(t, vz, wx, wy, g);
    s4r_base(t, c);
    const double a = g[0] + g[1], b = g[2] + g[3];
    gxz = r * (c[0] * a + c[2] * b);
    gyz = r * (c[1] * a + c[3] * b);
}

// s4r_shear_forces: adds the nodal forces and moments of the shear resultants Q, s the area times the root of the slenderness factor.
// Notes: the transpose of s4r_centre_shear.
// References: s4r_hourglass.py, shear_forces (torch reference).
FEX_HD inline void s4r_shear_forces(const double* xl, const double* yl, const double* Q, double s, double* fz, double* mx, double* my) {
    S4rSides t;
    double c[4];
    s4r_sides(xl, yl, t);
    s4r_base(t, c);
    const double a = s * (c[0] * Q[0] + c[1] * Q[1]), b = s * (c[2] * Q[0] + c[3] * Q[1]), f[4] = {a, a, b, b};
    s4r_nodal(t, f, fz, mx, my);
}

// s4r_hourglass: nodal forces and moments of the hourglass control of element e, added to fx .. my (element axes).
// Notes:
//   vx .. wy nodal velocities, xl, yl coordinates, bx, by gradients of the shape functions at the centre, A the area; on the removal factor (0: deleted,
//   or a triangle). The thickness is that of the end of the increment. Books the work with the mean of the forces of both ends.
// References:
//   s4r_hourglass.py, hourglass (torch reference).
FEX_HD inline void s4r_hourglass(const ShellArrays& S, int e, const double* vx, const double* vy, const double* vz, const double* wx, const double* wy,
                                 const double* xl, const double* yl, const double* bx, const double* by, double A, double on, double dt, double* fx,
                                 double* fy, double* fz, double* mx, double* my) {
    const double Gm[4] = {1., -1., 1., -1.}, decay = 0.99800199866733308;                     // exp(-1 / 500)
    double sx = 0., sy = 0., s = 0., gam[4], q[6] = {0., 0., 0., 0., 0., 0.}, g[4];
    for (int a = 0; a < 4; a++) { sx += Gm[a] * xl[a]; sy += Gm[a] * yl[a]; s += bx[a] * bx[a] + by[a] * by[a]; }
    for (int a = 0; a < 4; a++) {
        gam[a] = Gm[a] - sx * bx[a] - sy * by[a];
        q[0] += gam[a] * vx[a]; q[1] += gam[a] * vy[a]; q[2] += gam[a] * wx[a]; q[3] += gam[a] * wy[a];
    }
    const double* k = S.khg + 7 * e;
    S4rSides t;
    s4r_sides(xl, yl, t);
    s4r_side_shear(t, vz, wx, wy, g);
    for (int i = 0; i < 4; i++) q[4] += k[3 + i] * g[i];
    q[5] = -g[0] + g[1] - g[2] + g[3];
    const double h = S.thk[e], km = S.hga[12 * e + 11] * k[0] * h * (A * s), kr = km * h * h, ks = 2. * (A * s) * k[1] / (1. + 0.25e-4 * A / (h * h));
    const double K[6] = {km, km, kr, kr, ks, 0.001 * ks};
    double *H = S.hga + 12 * e, F[6], w = 0.;
    for (int i = 0; i < 6; i++) {
        const double d = q[i] * (on * dt);
        double F0 = H[i];
        if (i < 4) {
            F0 += H[6 + i];
            H[i] = H[i] + 0.1001 * K[i] * d;
            H[6 + i] = decay * H[6 + i] + 0.9 * K[i] * d;
            F[i] = H[i] + H[6 + i];
        } else {
            H[i] = H[i] + K[i] * d;
            F[i] = H[i];
        }
        w += 0.5 * (F0 + F[i]) * d;
        F[i] = F[i] * on;
    }
    for (int a = 0; a < 4; a++) {
        fx[a] = fx[a] + F[0] * gam[a]; fy[a] = fy[a] + F[1] * gam[a];
        mx[a] = mx[a] + F[2] * gam[a]; my[a] = my[a] + F[3] * gam[a];
    }
    const double f[4] = {F[4] * k[3] - F[5], F[4] * k[4] + F[5], F[4] * k[5] - F[5], F[4] * k[6] + F[5]};
    s4r_nodal(t, f, fz, mx, my);
    S.ehg[e] = S.ehg[e] + w;
    S.eint[e] = S.eint[e] + w;
}

// s4r_keep: copies the stresses of the points of element e to s0 (3 N).
// References: none (elementary algorithm).
FEX_HD inline void s4r_keep(const ShellParams& P, const ShellArrays& S, int e, double* s0) {
    const double* s = S.sig + 3 * ((int64_t)P.N * e);
    for (int i = 0; i < 3 * P.N; i++) s0[i] = s[i];
}

// s4r_flow_factor: factor of the hourglass modulus of S4R while the material flows, last two columns of S.hga.
//
// Parameters:
//   s0          stresses (3 N) at the start of the increment; S.sig has those of the end
//   de, dk, t   increments of the membrane strains and curvatures, thickness at the start of the increment
//
// Notes:
//   m = max(0.1, dsig : de' / (2 G de' : de')) at each point, at most 1, and 1 at a point that does not strain (de' the deviator of the strain increment);
//   y = (y + sum w m) / 2, x = max(y, (x + y) / 2). Not for sections of plies.
// References:
//   s4r_hourglass.py, flow_factor (torch reference).
FEX_HD inline void s4r_flow_factor(const ShellParams& P, const ShellArrays& S, int e, const double* s0, const double* de, const double* dk, double t) {
    const double E = P.m.E, nu = P.m.nu, *s1 = S.sig + 3 * ((int64_t)P.N * e);
    double sum = 0.;
    for (int k = 0; k < P.N; k++) {
        const double z = P.zeta[k] * t, d0 = de[0] + z * dk[0], d1 = de[1] + z * dk[1], g = de[2] + z * dk[2];
        const double a = s1[3 * k] - s0[3 * k], b = s1[3 * k + 1] - s0[3 * k + 1], c = s1[3 * k + 2] - s0[3 * k + 2];
        const double d3 = (1. - 2. * nu) / E * (a + b) - d0 - d1, m3 = (d0 + d1 + d3) / 3., e1 = d0 - m3, e2 = d1 - m3, e3 = d3 - m3;
        const double ee = e1 * e1 + e2 * e2 + e3 * e3 + 0.5 * g * g;
        double m = 1.;
        if (ee >= 1e-24) {
            m = (a * e1 + b * e2 + c * g) * (1. + nu) / (E * ee);
            m = m < 0.1 ? 0.1 : (m > 1. ? 1. : m);
        }
        sum += P.wN[k] * m;
    }
    double* H = S.hga + 12 * e + 10;
    const double y = 0.5 * (H[0] + sum), z = 0.5 * (H[1] + y);
    H[0] = y;
    H[1] = y > z ? y : z;
}
