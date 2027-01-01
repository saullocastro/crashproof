// =======================================================================================
// fex_hex_hg.h: hourglass control of C3D8R of Abaqus/Explicit (HexParams.hg 4 'abaqus', 5 'abaqus_stiffness', 6 'enhanced').
//
// The equations, what is documented and what is observed are in crashproof/explicit/c3d8r_hourglass.py, the torch reference. Templates over the
// number type T of fex_simd.h: double (one element, host and CUDA) or a vector of the CPU. Included after fex_simd.h, in the same namespace.
// Patterns: q and the forces have the index 4 i + k, direction i, pattern k.
// =======================================================================================

constexpr double HH_CONTROL = 1. / 120., HH_STAYS = 0.1, HH_DECAY = 0.99900049983337502, HH_HALF = 0.99950012497916929;   // e^(-1/1000), its square root
constexpr double HH_FLOOR = 0.1, HH_STILL = 1e-12, HH_FLOOR_ENHANCED = 0.02, HH_KEEPS = 0.0043, HH_NOISE = 1e-26;

// hh_enhanced: forces o on the patterns for the displacements q along the unit natural axes ('enhanced').
// Parameters: f factor of the shear modulus; a (3,) lengths of the natural axes; V volume.
// References: c3d8r_hourglass.py, enhanced_stiffness, trilinear.
template <class T>
FEX_HD inline void hh_enhanced(double G, double nu, T f, const T* a, T V, const T* q, T* o) {
    const double K3 = 2. * G * (1. + nu) / (1. - 2. * nu);
    const T Gs = f * G, n = (K3 - 2. * Gs) / (2. * K3 + 2. * Gs), m = 1. - n, p = V * Gs * (1. / 192.);
    const T ia[3] = {1. / a[0], 1. / a[1], 1. / a[2]}, n1 = 2. / m, n2 = n * n1, k = n / m, c = (1. + n) * (1. - 2. * n) / m, c2 = 1. - n * n,
            n3 = (2. / 3.) * (1. + n);
    T h[3][3];
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) h[i][j] = p * ia[i] * ia[j];
    for (int i = 0; i < 3; i++) {
        const int j = (i + 1) % 3, l = (i + 2) % 3;
        const T B = (a[i] * ia[j]) * (a[i] * ia[j]), C = (a[i] * ia[l]) * (a[i] * ia[l]), w = 1. + k * (B + C);
        o[5 * i] = (h[j][j] + h[l][l]) * q[5 * i] + h[i][j] * q[5 * j] + h[i][l] * q[5 * l];
        o[4 * i + j] = n1 * h[i][i] * q[4 * i + j] + n2 * h[i][j] * q[4 * j + i];
        o[4 * i + l] = n1 * h[i][i] * q[4 * i + l] + n2 * h[i][l] * q[4 * l + i];
        o[4 * i + 3] = n3 * h[i][i] * q[4 * i + 3] / (c + c2 * w * w / (B * B + C * C + 2. * n * B * C));
    }
}

// hh_modulus: effective shear modulus of an increment over the elastic one, from the increments of strain d and stress sn - so; 1 for a point that stands still.
// References: c3d8r_hourglass.py, effective_modulus.
template <class T>
FEX_HD inline T hh_modulus(double G, const T* d, const T* so, const T* sn) {
    const T tr = (d[0] + d[1] + d[2]) * (1. / 3.), one = 0. * tr + 1., lim = 0. * tr + HH_STILL * HH_STILL;
    T num = 0. * tr, den = 0. * tr;
    for (int i = 0; i < 6; i++) {
        const T e = i < 3 ? d[i] - tr : 0.5 * d[i], w = (i < 3 ? 1. : 2.) * e;
        num = num + (sn[i] - so[i]) * w;
        den = den + e * w;
    }
    return sel(den < lim, one, num / (2. * G * sel(den < lim, one, den)));
}

// hh_flow: factor of the stiffness of the kinds 4 and 5 from hh_modulus m and the factor x of the increment before.
// References: c3d8r_hourglass.py, flow_factor.
template <class T>
FEX_HD inline T hh_flow(T m, T x) {
    const T one = 0. * m + 1., c = vmin(vmax(m, HH_FLOOR * one), one);
    return vmax(c, 0.5 * (x + c));
}

// hh_hard: the same for kind 6, before its lower limit: H slope of the hardening (0 if the material has none), ep plastic strain; table: the hardening is tabulated.
// References: c3d8r_hourglass.py, hardening_factor.
template <class T>
FEX_HD inline T hh_hard(double E, double G, T H, T ep, T m, T x, bool table) {
    const T z = 0. * m, one = z + 1., r = H / (E > 0. ? E : 1.), t = z + (table ? 1. : 0.);              // a foam has no E, and no slope H
    T f = vmin(vmax((1. - m) * (1. + H / (3. * G)), z), one);
    f = sel((t > z) & (ep > z) & (r >= z + HH_KEEPS), one, f);
    const T b = 1. - f * (1. - r);
    return sel(b < x, 0.5 * (x + b), 0.1 * x + 0.9 * b);
}

// hh_work: the force q1 of the end of an increment such that its work w does not become negative; q0 force of the start, p displacement, lim energy of round-off.
// References: c3d8r_hourglass.py, positive_work.
template <class T>
FEX_HD inline void hh_work(T q0, T& q1, T p, T lim, T& w) {
    const T n = w + 0.5 * (q0 + q1) * p, z = 0. * p;
    q1 = sel(n < z - lim, -q0 - 2. * w / sel(n < z - lim, p, z + 1.), q1);
    w = sel(n < z - lim, z, n);
}

// hh_relax: kinds 4 (relax) and 5: 12 forces q and 12 relaxing forces r of an elastic element in the frame E (columns), their work w in the global axes; p displacements
// in the frame, k stiffness of the elastic element, x factor of the flow, lim energy of round-off, d what an increment leaves of r. Returns the work of the increment.
template <class T>
FEX_HD inline T hh_relax(const T* E, T k, T x, T lim, T d, bool relax, const T* p, T* q, T* r, T* w) {
    T sum = 0. * k;
    for (int c = 0; c < 4; c++) {
        T q0[3], q1[3], g0[3], g1[3], pg[3];
        for (int i = 0; i < 3; i++) {
            const int n = 4 * i + c;
            const T el = k * p[n], dr = relax ? (d - 1.) * r[n] + (1. - HH_STAYS) * HH_HALF * el : 0. * k;
            q0[i] = q[n];
            q1[i] = q[n] + x * ((relax ? HH_STAYS : 1.) * el + dr);
            r[n] = r[n] + dr;
        }
        for (int i = 0; i < 3; i++) {
            g0[i] = E[3 * i] * q0[0] + E[3 * i + 1] * q0[1] + E[3 * i + 2] * q0[2];
            g1[i] = E[3 * i] * q1[0] + E[3 * i + 1] * q1[1] + E[3 * i + 2] * q1[2];
            pg[i] = E[3 * i] * p[c] + E[3 * i + 1] * p[4 + c] + E[3 * i + 2] * p[8 + c];
            const T old = g1[i];
            hh_work<T>(g0[i], g1[i], pg[i], lim, w[4 * i + c]);
            g1[i] = g1[i] - old;
        }
        for (int i = 0; i < 3; i++) {
            const int n = 4 * i + c;
            q[n] = q1[i] + E[i] * g1[0] + E[3 + i] * g1[1] + E[6 + i] * g1[2];
            sum = sum + 0.5 * (q0[i] + q[n]) * p[n];
        }
    }
    return sum;
}

// hh_bound: bound of the stiffness of the control on a vector gamma_k and a direction; g (3, 3) the natural axes as columns, bb the sum of the squares of b.
// Notes: largest row sum of the matrix of hh_enhanced, times that of the cosines between the natural axes; elastic modulus.
// References: step_bound.py, hourglass_bounds.
template <class T>
FEX_HD inline T hh_bound(int kind, double G, double nu, const T* g, T V, T bb) {
    if (kind != 6) return G * HH_CONTROL * bb / V;
    T ia[3], m = 0. * V, c = 0. * V;
    for (int j = 0; j < 3; j++) ia[j] = 1. / vsqrt(g[j] * g[j] + g[3 + j] * g[3 + j] + g[6 + j] * g[6 + j]);
    const T si = ia[0] + ia[1] + ia[2];
    const double n1 = 2. / (1. - nu), n2 = 2. * fabs(nu) / (1. - nu);
    for (int i = 0; i < 3; i++) {
        const int j = (i + 1) % 3, l = (i + 2) % 3;
        m = vmax(m, ia[j] * ia[j] + ia[l] * ia[l] + ia[i] * (si - ia[i]));
        m = vmax(m, n1 * ia[i] * ia[i] + n2 * ia[i] * vmax(ia[j], ia[l]));
        T s = 0. * V + 1.;
        for (int k = 0; k < 3; k++)
            if (k != i) s = s + vabs(g[i] * g[k] + g[3 + i] * g[3 + k] + g[6 + i] * g[6 + k]) * ia[i] * ia[k];
        c = vmax(c, s);
    }
    return G * V * (1. / 192.) * m * c;
}
