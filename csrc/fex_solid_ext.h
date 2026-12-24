// =======================================================================================
// fex_solid_ext.h: parsers of the point material (SolidMat, MatExt) in the settings vectors, shared by the
// bindings of the solid blocks (fex_solid_bind.h) and of the shell blocks (fex_shell_bind.h).
// Needs TORCH_CHECK (a torch header included before): host code only.
// =======================================================================================
#pragma once
#include "fex_solid.h"

namespace fexv {

// Material extension (MatExt), the last NMATX entries of every settings vector:
//   0 therm 1 tm 2 t_ref 3 t_melt 4 heat 5 fm 6 k0 7 nsv 8 i_eps 9 i_lc 10 i_sig 11 i_crit
//   12 ccur 13 npts 14 ti 15 hsplit 16 csrc 17 nmech 18 comb 19 del 20 i_D 21 i_W 22 dmax
//   23 visc, then per mechanism k (16 entries from 24 + 16 k): ini evo kind soft ftoff ks
//   d1 d2 d3 d4 d5 jtm jtr jed0 val alpha; then c10 c01 d1 (Neo-Hooke / Mooney-Rivlin, not read);
//   then NHYPX entries of the hyperelastic materials, Prony series and Mullins effect (from
//   NMATX0, MatExt): 0 hb 1 hw 2 nt 3 hvol 4 nd 5 np 6 pdf 7 hK 8 hDab 9 omg 10 omk 11 mr 12 mm
//   13 mbeta 14 mrsp, per term k < MAXHT (from 15 + 5 k) hti htj tc t1 t2, per volumetric term
//   k < MAXHD (from 15 + 5 MAXHT + 4 k) dex dc1 dc2 dD, per Prony term k < MAXPRONY (from
//   15 + 5 MAXHT + 4 MAXHD + 7 k) ptau pg pk pg2 pk2 pg4 pk4;
//   then NFAILX entries of the failure criteria of a FailureMaterial (from NMATX0 + NHYPX):
//   0 ncrit 1 fsoft 2 fmode, then per criterion c (4 entries from 3 + 4 c) ctype cic cdel cpoff
constexpr int NMATX0 = 24 + 16 * MAXMECH + 3;
constexpr int NHYPX = 15 + 5 * MAXHT + 4 * MAXHD + 7 * MAXPRONY;
constexpr int NFAILX = 3 + 4 * MAXCRIT;
constexpr int NMATX = NMATX0 + NHYPX + NFAILX;
// (cmax: largest criterion kind the caller evaluates: 4 solids, 5 shells with FLDFailure)
inline MatExt parse_ext(const double* x, int cmax = 4) {
    MatExt X;
    X.therm = (int)x[0]; X.tm = x[1]; X.t_ref = x[2]; X.t_melt = x[3]; X.heat = x[4];
    X.fm = (int)x[5]; X.k0 = (int)x[6]; X.nsv = (int)x[7]; X.i_eps = (int)x[8]; X.i_lc = (int)x[9];
    X.i_sig = (int)x[10]; X.i_crit = (int)x[11]; X.ccur = (int)x[12]; X.npts = (int)x[13]; X.ti = (int)x[14];
    X.hsplit = (int)x[15]; X.csrc = (int)x[16]; X.nmech = (int)x[17]; X.comb = (int)x[18]; X.del = (int)x[19];
    X.i_D = (int)x[20]; X.i_W = (int)x[21]; X.dmax = x[22]; X.visc = x[23];
    for (int k = 0; k < MAXMECH; k++) {
        const double* y = x + 24 + 16 * k;
        X.ini[k] = (int)y[0]; X.evo[k] = (int)y[1]; X.kind[k] = (int)y[2]; X.soft[k] = (int)y[3];
        X.ftoff[k] = (int)y[4]; X.ks[k] = y[5];
        for (int j = 0; j < 5; j++) X.d[k][j] = y[6 + j];
        X.jtm[k] = y[11]; X.jtr[k] = y[12]; X.jed0[k] = y[13]; X.val[k] = y[14]; X.alpha[k] = y[15];
    }
    X.c10 = x[24 + 16 * MAXMECH]; X.c01 = x[25 + 16 * MAXMECH]; X.d1 = x[26 + 16 * MAXMECH];
    const double* h = x + NMATX0;
    X.hb = (int)h[0]; X.hw = (int)h[1]; X.nt = (int)h[2]; X.hvol = (int)h[3]; X.nd = (int)h[4];
    X.np = (int)h[5]; X.pdf = (int)h[6]; X.hK = h[7]; X.hDab = h[8]; X.omg = h[9]; X.omk = h[10];
    X.mr = h[11]; X.mm = h[12]; X.mbeta = h[13]; X.mrsp = h[14];
    for (int k = 0; k < MAXHT; k++) {
        const double* y = h + 15 + 5 * k;
        X.hti[k] = (int)y[0]; X.htj[k] = (int)y[1]; X.tc[k] = y[2]; X.t1[k] = y[3]; X.t2[k] = y[4];
    }
    for (int k = 0; k < MAXHD; k++) {
        const double* y = h + 15 + 5 * MAXHT + 4 * k;
        X.dex[k] = (int)y[0]; X.dc1[k] = y[1]; X.dc2[k] = y[2]; X.dD[k] = y[3];
    }
    for (int k = 0; k < MAXPRONY; k++) {
        const double* y = h + 15 + 5 * MAXHT + 4 * MAXHD + 7 * k;
        X.ptau[k] = y[0]; X.pg[k] = y[1]; X.pk[k] = y[2]; X.pg2[k] = y[3]; X.pk2[k] = y[4]; X.pg4[k] = y[5];
        X.pk4[k] = y[6];
    }
    TORCH_CHECK(X.nt >= 0 && X.nt <= MAXHT && X.nd >= 0 && X.nd <= MAXHD && X.np >= 0 && X.np <= MAXPRONY,
                "fex_solid: hyperelastic terms");
    const double* f = x + NMATX0 + NHYPX;       // failure criteria of the FailureMaterial
    X.ncrit = (int)f[0]; X.fsoft = (int)f[1]; X.fmode = (int)f[2];
    for (int c = 0; c < MAXCRIT; c++) {
        X.ctype[c] = (int)f[3 + 4 * c]; X.cic[c] = (int)f[4 + 4 * c];
        X.cdel[c] = (int)f[5 + 4 * c]; X.cpoff[c] = (int)f[6 + 4 * c];
    }
    TORCH_CHECK(X.nmech >= 0 && X.nmech <= MAXMECH, "fex_solid: damage mechanisms");
    TORCH_CHECK(!X.fm || (X.nsv <= MAXSVS && X.ncrit >= 1 && X.ncrit <= MAXCRIT && X.fmode >= 1 && X.fmode <= 3),
                "fex_solid: FailureMaterial state variables and criteria");
    for (int c = 0; X.fm && c < X.ncrit; c++)
        TORCH_CHECK(X.ctype[c] >= 0 && X.ctype[c] <= cmax && X.cic[c] > 0 && X.cic[c] < X.nsv &&
                    (X.ctype[c] != 0 || (X.nmech >= 1 && X.cic[c] == X.i_crit)), "fex_solid: failure criterion");
    return X;
}

// Point material without the extension, NMATB entries: 0 type 1 E 2 nu 3 rho 4 G 5 K 6 lam 7 wave
//   8 pres 9 rm 10 maxit 11 tol 12 htype 13 a 14 b 15 n 16 eps_max 17 sig_max 18 c 19 eps_dot0
//   20 icc 21 vp 22 nrate 23 logi 24.. rates (MAXRATE) then off (MAXRATE + 1)
constexpr int NMATB = 24 + 2 * MAXRATE + 1;
// parse_mat: SolidMat M of the NMATB material entries q (layout above).
// Notes: does not write the extension M.x, which parse_ext reads; no checks.
// References:
//   fused_solid.py, _material_params (writes the entries).
inline void parse_mat(const double* q, SolidMat& M) {
    M.type = (int)q[0]; M.E = q[1]; M.nu = q[2]; M.rho = q[3]; M.G = q[4]; M.K = q[5]; M.lam = q[6];
    M.wave = q[7]; M.pres = (int)q[8]; M.rm = (int)q[9]; M.maxit = (int)q[10]; M.tol = q[11];
    M.htype = (int)q[12]; M.a = q[13]; M.b = q[14]; M.n = q[15]; M.eps_max = q[16]; M.sig_max = q[17];
    M.c = q[18]; M.eps_dot0 = q[19]; M.icc = (int)q[20]; M.vp = (int)q[21]; M.nrate = (int)q[22];
    M.logi = (int)q[23];
    for (int k = 0; k < MAXRATE; k++) M.rates[k] = q[24 + k];
    for (int k = 0; k <= MAXRATE; k++) M.off[k] = (int)q[24 + MAXRATE + k];
}

}  // namespace fexv
