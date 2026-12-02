"""ccf3d (v0.9) material update, vectorised over material points (PyTorch, fp64).

Port of the Fortran routine ``ccfcore`` of
~/2026_paper_Humberto_graph_NN/scripts/umat/ccf3d_vumat.f as called by its VUMAT wrapper
(afix = -1: no tangent, fracture plane searched in every call, bound skip of v0.9).
Formulation: notes/umat_formulation.md of that project. Every floating-point expression is
written in the same order of operations as the Fortran (no reassociation), so that the
port agrees with gfortran to round-off of the transcendental functions (torch's sin, cos,
atan2, exp, sqrt vs libm).

Component order 11, 22, 33, 12, 13, 23 (ccfcore order), engineering shear strains.
PROPS (23): E1 E2 E3 nu12 nu13 nu23 G12 G13 G23 XT XC YT YC SL G1+ G1- G2+ G2- G6
alpha0(deg) eta dmax l(override, 0 = use charlen).
SDV (24): r1+ r1- r2+ r2- d1 d2 d3 d6 d1+ d1- d2+ d2- phi1+ phi1- phi2 alpha*(deg)
psi(deg) W Wdiss l snap phiC(deg) phi0(deg) status.  VUMAT state (31): + 25-30 total
strain (ccfcore order), 31 deletion flag (1 active, 0 once SDV 24 >= 0.5).

Host-device synchronisation: none, except in plane-search mode ``search='compact'``
(default), which compacts the points that need the fracture-plane search with
``torch.nonzero`` (one sync per call on CUDA). ``search=<int capacity>`` is sync-free:
the points are compacted into a fixed-size buffer of that capacity; if more points need
the search, the excess points keep the bound value (WRONG for them) and the device
tensor ``CCF3D.last_overflow`` is True; the caller checks it when it synchronises anyway.
``search=n`` (capacity >= n) is the dense, always-exact sync-free variant.
"""
import math

import torch

__all__ = ['CCF3D', 'ccf3d_update', 'vumat_ccf3d', 'NSDV', 'NSDV_VUMAT']

NSDV = 24
NSDV_VUMAT = 31


def _sq(x):
    return x*x


class CCF3D:
    """Material constants of ccf3d derived once from the 23 PROPS (Python floats, computed
    with libm in the Fortran order) plus the per-device tensors of the plane-search grid."""

    def __init__(self, props):
        p = [float(v) for v in props]
        if len(p) < 23:
            raise ValueError('ccf3d needs 23 props')
        p = p[:23]
        self.props = tuple(p)
        pi = 4.0*math.atan(1.0)
        self.pi = pi
        (self.e1, self.e2, self.e3, self.v12, self.v13, self.v23, self.g12, self.g13,
         self.g23, self.xt, self.xc, self.yt, self.yc, self.sl, self.gf1p, self.gf1m,
         self.gf2p, self.gf2m, self.gf6) = p[:19]
        a0 = p[19]*pi/180.0
        self.a0 = a0
        self.eta = p[20]
        dmax = p[21]
        if dmax <= 0.0:
            dmax = 0.999
        self.dmax = dmax
        self.l_override = p[22]
        # friction and transverse shear strength [P, Eqs. (136)-(138)]
        etat = -1.0/math.tan(2.0*a0)
        stt = self.yc*math.cos(a0)*(math.sin(a0) + math.cos(a0)/math.tan(2.0*a0))
        etal = etat*self.sl/stt
        self.etat, self.stt, self.etal = etat, stt, etal
        # misalignment angle at failure [M, Eq. (12)]
        tmp = self.sl/self.xc + etal
        disc = 1.0 - 4.0*tmp*self.sl/self.xc
        self.isnap_add = 0
        if disc < 0.0:
            disc = 0.0
            self.isnap_add = 10
        phic = math.atan((1.0 - math.sqrt(disc))/(2.0*tmp))
        phi0 = phic - phic*self.xc/self.g12
        self.phic, self.phi0 = phic, phi0
        self.phic_deg = phic*180.0/pi
        self.phi0_deg = phi0*180.0/pi
        self.sp = math.sin(phic)
        self.cp = math.cos(phic)
        self.cc_ss = self.cp*self.cp - self.sp*self.sp
        self.etal_m1 = etal - 1.0
        self.two_sl = 2.0*self.sl
        self.sl2 = self.sl*self.sl
        self.bound_ok = (etat >= 0.0 and etal >= 0.0)
        # effective stress (effstr): constant parts of M
        self.m11, self.m22, self.m33 = 1.0/self.e1, 1.0/self.e2, 1.0/self.e3
        self.c12 = -self.v12/self.e1     # m(1,2) = c12*q2, m(2,1) = c12*q1
        self.c13 = -self.v13/self.e1     # m(1,3) = c13*q3, m(3,1) = c13*q1
        self.c23 = -self.v23/self.e2     # m(2,3) = c23*q3, m(3,2) = c23*q2
        # crack band (aparm): (X, E, G) per mode, 2 E G and X^2 parts kept in order
        self.modes = ((self.xt, self.e1, self.gf1p), (self.xc, self.e1, self.gf1m),
                      (self.yt, self.e2, self.gf2p), (self.yc, self.e2, self.gf2m),
                      (self.sl, self.g12, self.gf6))
        # plane-search grid k = -1..180 (k*h, h = pi/180): libm trig of the grid angles
        h = pi/180.0
        self.h = h
        ang = [float(k)*h for k in range(-1, 181)]
        self._grid_host = (
            [math.cos(2.0*a) for a in ang], [math.sin(2.0*a) for a in ang],
            [math.cos(a) for a in ang], [math.sin(a) for a in ang])
        self.a0_trig = (math.cos(2.0*a0), math.sin(2.0*a0), math.cos(a0), math.sin(a0))
        self._grid = {}
        self.last_overflow = None

    # ------------------------------------------------------------------
    def grid(self, ref):
        key = (ref.device, ref.dtype)
        g = self._grid.get(key)
        if g is None:
            g = tuple(torch.tensor(v, dtype=ref.dtype, device=ref.device)
                      for v in self._grid_host)
            self._grid[key] = g
        return g

    # ------------------------------------------------------------------
    def _plane(self, s2, s3, s4, s5, s6, c2a, s2a, ca, sa):
        """phi on the plane(s) given by the trig values (broadcast); returns (f, sn)"""
        sn = 0.5*(s2 + s3) + 0.5*(s2 - s3)*c2a + s6*s2a
        tt = -0.5*(s2 - s3)*s2a + s6*c2a
        tl = s4*ca + s5*sa
        fpos = torch.sqrt(_sq(sn/self.yt) + _sq(tt/self.stt) + _sq(tl/self.sl))
        att = tt.abs()
        atl = tl.abs()
        th = torch.atan2(atl, att)
        tte = torch.clamp_min(att + self.etat*sn*torch.cos(th), 0.0)
        tle = torch.clamp_min(atl + self.etal*sn*torch.sin(th), 0.0)
        fneg = torch.sqrt(_sq(tte/self.stt) + _sq(tle/self.sl))
        return torch.where(sn >= 0.0, fpos, fneg), sn

    def _plane_angle(self, s2, s3, s4, s5, s6, a):
        a2 = 2.0*a
        return self._plane(s2, s3, s4, s5, s6, torch.cos(a2), torch.sin(a2),
                           torch.cos(a), torch.sin(a))

    def matphi(self, st):
        """fracture-plane search (subroutine matphi) on st (m, 6): (f, alp, sn)"""
        s2, s3, s4, s5, s6 = (st[:, i:i + 1] for i in range(1, 6))
        c2a, s2a, ca, sa = self.grid(st)
        fg, sng = self._plane(s2, s3, s4, s5, s6, c2a, s2a, ca, sa)   # (m, 182)
        # grid k = 0..179 at columns 1..180; first maximum as the Fortran strict '>'
        kb = torch.argmax(fg[:, 1:181], dim=1, keepdim=True) + 1      # column of k_best
        f = torch.gather(fg, 1, kb).squeeze(1)
        sn = torch.gather(sng, 1, kb).squeeze(1)
        fm = torch.gather(fg, 1, kb - 1).squeeze(1)
        fp = torch.gather(fg, 1, kb + 1).squeeze(1)
        alp = (kb.squeeze(1) - 1).to(st.dtype)*self.h
        s2, s3, s4, s5, s6 = (st[:, i] for i in range(1, 6))
        # parabolic refinement
        den = fm - 2.0*f + fp
        neg = den < 0.0
        da = 0.5*(fm - fp)/torch.where(neg, den, torch.ones_like(den))*self.h
        fb, snb = self._plane_angle(s2, s3, s4, s5, s6, alp + da)
        take = neg & (fb > f)
        f = torch.where(take, fb, f)
        alp = torch.where(take, alp + da, alp)
        sn = torch.where(take, snb, sn)
        # the pure-compression angle alpha0
        fb, snb = self._plane(s2, s3, s4, s5, s6, *self.a0_trig)
        take = fb > f
        f = torch.where(take, fb, f)
        alp = torch.where(take, torch.full_like(alp, self.a0), alp)
        sn = torch.where(take, snb, sn)
        alp = torch.where(alp < 0.0, alp + self.pi, alp)
        alp = torch.where(alp >= self.pi, alp - self.pi, alp)
        return f, alp, sn

    # ------------------------------------------------------------------
    def _effstr(self, eps, q1, q2, q3):
        m11, m22, m33 = self.m11, self.m22, self.m33
        m12 = self.c12*q2
        m13 = self.c13*q3
        m21 = self.c12*q1
        m23 = self.c23*q3
        m31 = self.c13*q1
        m32 = self.c23*q2
        a11 = m22*m33 - m23*m32
        a12 = m13*m32 - m12*m33
        a13 = m12*m23 - m13*m22
        a21 = m23*m31 - m21*m33
        a22 = m11*m33 - m13*m31
        a23 = m13*m21 - m11*m23
        a31 = m21*m32 - m22*m31
        a32 = m12*m31 - m11*m32
        a33 = m11*m22 - m12*m21
        det = m11*a11 + m12*a21 + m13*a31
        e1, e2, e3 = eps[:, 0], eps[:, 1], eps[:, 2]
        sh1 = a11*e1/det + a12*e2/det + a13*e3/det
        sh2 = a21*e1/det + a22*e2/det + a23*e3/det
        sh3 = a31*e1/det + a32*e2/det + a33*e3/det
        return sh1, sh2, sh3, self.g12*eps[:, 3], self.g13*eps[:, 4], self.g23*eps[:, 5]

    def _rvisc(self, rold, phi, dt):
        if self.eta > 0.0:
            new = (self.eta*rold + dt*phi)/(self.eta + dt)
        else:
            new = phi
        return torch.where(phi > rold, new, rold)

    def _dlaw(self, r, a):
        arg = torch.clamp_min(a*(1.0 - r), -700.0)
        d = torch.clamp_max(1.0 - torch.exp(arg)/r, self.dmax)
        return torch.where(r > 1.0, d, torch.zeros_like(d))

    # ------------------------------------------------------------------
    def update(self, e0, de, s0, sv, dt, charlen, search='compact'):
        """ccfcore(afix = -1) on n points. e0, de, s0: (n, 6); sv: (n, 24) (more columns
        are ignored); dt: float or 0-d tensor; charlen: (n,). Returns (s1, sv1)."""
        pi = self.pi
        n = e0.shape[0]
        sv = sv[:, :NSDV]
        eps = e0 + de
        one = torch.ones_like(eps[:, 0])
        zero = torch.zeros_like(one)
        if self.l_override > 0.0:
            el = torch.full_like(one, self.l_override)
        else:
            el = charlen.to(eps.dtype).expand(n)
        # effective stress E9 (damage of the start of the increment)
        q1 = 1.0 - torch.clamp(sv[:, 4], 0.0, 0.999999)
        q2 = 1.0 - torch.clamp(sv[:, 5], 0.0, 0.999999)
        q3 = 1.0 - torch.clamp(sv[:, 6], 0.0, 0.999999)
        s1_, s2_, s3_, s4_, s5_, s6_ = self._effstr(eps, q1, q2, q3)
        st = torch.stack((s1_, s2_, s3_, s4_, s5_, s6_), dim=1)
        isnap = torch.floor(sv[:, 20] + 0.5) + float(self.isnap_add)

        # fibre modes; kink plane frozen once r1- > 1 (E12)
        ifpsi = sv[:, 1] > 1.0
        psi_frozen = sv[:, 16]*pi/180.0
        tens = s1_ >= 0.0
        f1p = torch.where(tens, torch.clamp_min(s1_/self.xt, 0.0), zero)
        rr = torch.sqrt(_sq(0.5*(s2_ - s3_)) + s6_*s6_)
        sm = s1_.abs() + s2_.abs() + s3_.abs() + s4_.abs() + s5_.abs() + s6_.abs()
        psi_new = torch.where(rr > 1e-6*sm, 0.5*torch.atan2(2.0*s6_, s2_ - s3_),
                              torch.atan2(s5_, s4_))
        psi_k = torch.where(ifpsi, psi_frozen, psi_new)
        c2p = torch.cos(2.0*psi_k)
        s2p = torch.sin(2.0*psi_k)
        s2psi = 0.5*(s2_ + s3_) + 0.5*(s2_ - s3_)*c2p + s6_*s2p
        t12psi = (s4_*torch.cos(psi_k) + s5_*torch.sin(psi_k)).abs()
        sp, cp = self.sp, self.cp
        s2m = s1_*sp*sp + s2psi*cp*cp - 2.0*t12psi*sp*cp
        t12m = (s2psi - s1_)*sp*cp + t12psi*self.cc_ss
        fk = torch.clamp_min(t12m.abs() + self.etal*s2m, 0.0)/self.sl
        fk = torch.minimum(fk, torch.clamp_min(self.etal_m1*s1_/self.two_sl, 0.0))
        f1m = torch.where(tens, zero, fk)
        psi = torch.where(tens, torch.where(ifpsi, psi_frozen, zero), psi_k)

        # matrix: bound of v0.9, search on the remaining points
        tmp = 0.5*(s2_ + s3_)
        disc = torch.sqrt(_sq(0.5*(s2_ - s3_)) + s6_*s6_)
        w = torch.sqrt(_sq(torch.clamp_min(tmp + disc, 0.0)/self.yt) + _sq(disc/self.stt)
                       + (s4_*s4_ + s5_*s5_)/self.sl2)
        f2 = w
        alp = sv[:, 15]*pi/180.0
        sn = tmp
        if self.bound_ok:
            need = w > torch.minimum(torch.clamp_min(sv[:, 2], 1.0),
                                     torch.clamp_min(sv[:, 3], 1.0))
        else:
            need = torch.ones_like(tens)
        f2, alp, sn = self._search(st, need, f2, alp, sn, search)
        f2p = torch.where(sn >= 0.0, f2, zero)
        f2m = torch.where(sn >= 0.0, zero, f2)

        # thresholds
        r1p = torch.clamp_min(sv[:, 0], 1.0)
        r1m = torch.clamp_min(sv[:, 1], 1.0)
        r2p = torch.clamp_min(sv[:, 2], 1.0)
        r2m = torch.clamp_min(sv[:, 3], 1.0)
        r1m = self._rvisc(r1m, f1m, dt)
        r1p = torch.maximum(self._rvisc(r1p, f1p, dt), r1m)
        r2m = self._rvisc(r2m, f2m, dt)
        r2p = torch.maximum(self._rvisc(r2p, f2p, dt), r2m)

        # crack band and snap-back flag
        A = []
        snap = torch.zeros_like(tens)
        for x, e, g in self.modes:
            den = 2.0*e*g - el*x*x
            bad = den <= 0.0
            snap = snap | bad
            A.append(torch.where(bad, torch.full_like(den, 1e6),
                                 2.0*el*x*x/torch.where(bad, one, den)))
        isnap = isnap + (snap & (torch.remainder(isnap, 10.0) == 0.0)).to(isnap.dtype)
        a1p, a1m, a2p, a2m, a6 = A

        d1p = self._dlaw(r1p, a1p)
        d1m = self._dlaw(r1m, a1m)
        d2p = self._dlaw(r2p, a2p)
        d2m = self._dlaw(r2m, a2m)
        d6r = self._dlaw(r2p, a6)
        d6 = torch.clamp_max(1.0 - (1.0 - d6r)*(1.0 - d1p), self.dmax)
        d1 = torch.where(tens, d1p, d1m)
        d2 = torch.where(s2_ >= 0.0, d2p, d2m)
        d3 = torch.where(s3_ >= 0.0, d2p, d2m)

        sig = torch.stack(((1.0 - d1)*s1_, (1.0 - d2)*s2_, (1.0 - d3)*s3_,
                           (1.0 - d6)*s4_, (1.0 - d6)*s5_, (1.0 - d6)*s6_), dim=1)
        wk = sv[:, 17]
        for i in range(6):
            wk = wk + 0.5*(s0[:, i] + sig[:, i])*de[:, i]
        ue = 0.5*sig[:, 0]*eps[:, 0]
        for i in range(1, 6):
            ue = ue + 0.5*sig[:, i]*eps[:, i]

        sv1 = torch.stack((
            r1p, r1m, r2p, r2m, d1, d2, d3, d6, d1p, d1m, d2p, d2m, f1p, f1m, f2,
            alp*180.0/pi, psi*180.0/pi, wk, wk - ue, el, isnap,
            torch.full_like(one, self.phic_deg), torch.full_like(one, self.phi0_deg),
            (d1 >= 0.99).to(one.dtype)), dim=1)
        return sig, sv1

    def _search(self, st, need, f2, alp, sn, search):
        n = st.shape[0]
        if search == 'compact':
            idx = torch.nonzero(need).squeeze(1)          # host-device sync on CUDA
            fs, als, sns = self.matphi(st.index_select(0, idx))
            f2 = f2.index_put((idx,), fs)
            alp = alp.index_put((idx,), als)
            sn = sn.index_put((idx,), sns)
            self.last_overflow = None
            return f2, alp, sn
        cap = int(search)
        if cap >= n:
            fs, als, sns = self.matphi(st)
            return (torch.where(need, fs, f2), torch.where(need, als, alp),
                    torch.where(need, sns, sn))
        # sync-free compaction into a buffer of fixed capacity (slot cap = discard)
        pos = torch.cumsum(need.to(torch.int64), 0) - 1
        slot = torch.where(need & (pos < cap), pos, torch.full_like(pos, cap))
        buf = torch.full((cap + 1,), n, dtype=torch.int64, device=st.device)
        buf.scatter_(0, slot, torch.arange(n, device=st.device))
        idx = buf[:cap]       # unused slots hold n: a dummy row, dropped after the scatter
        stx = torch.cat((st, st[:1]), 0)
        fs, als, sns = self.matphi(stx.index_select(0, idx))
        ext = lambda x: torch.cat((x, x[:1]), 0)            # noqa: E731
        f2 = ext(f2).index_put((idx,), fs)[:n]
        alp = ext(alp).index_put((idx,), als)[:n]
        sn = ext(sn).index_put((idx,), sns)[:n]
        self.last_overflow = pos[-1] >= cap
        return f2, alp, sn


_CACHE = {}


def get_material(props):
    key = tuple(float(v) for v in props[:23])
    m = _CACHE.get(key)
    if m is None:
        m = CCF3D(key)
        _CACHE[key] = m
    return m


def _props_obj(props):
    return props if isinstance(props, CCF3D) else get_material(props)


def ccf3d_update(props, e0, de, s0, sv, dt, charlen, search='compact'):
    """ccfcore (afix = -1). props: 23 floats or a CCF3D. Returns (s1 (n,6), sv1 (n,24))."""
    return _props_obj(props).update(e0, de, s0, sv, dt, charlen, search=search)


def vumat_ccf3d(props, e_tot, de, s0, sv31, dt, charlen, search='compact',
                packaging=False):
    """VUMAT wrapper of ccf3d_vumat.f in ccfcore order (11,22,33,12,13,23, engineering
    shear; the solver converts from/to the Abaqus 11,22,33,12,23,31 tensor shear).

    sv31: (n, 31) state: 1-24 ccfcore SDVs, 25-30 total strain at the start of the
    increment, 31 deletion flag. As in the Fortran, the start strain is SDV 25-30;
    ``e_tot`` (if not None) overrides it (it must then equal SDV 25-30 for a faithful
    replay). Returns (s1 (n, 6), sv31 new): SDV 25-30 = e0 + de, SDV 31 = 1, or 0 if the
    new SDV 24 >= 0.5 (recomputed in every call, as the Fortran). ``packaging=True`` is
    the stepTime = 0 call: undamaged elastic, state unchanged except SDV 31 = 1."""
    m = _props_obj(props)
    e0 = sv31[:, 24:30] if e_tot is None else e_tot
    if packaging:
        z = torch.zeros_like(de[:, 0])
        q = 1.0 - z
        sh = m._effstr(de, q, q, q)   # C0 de through the same inverse (not stiff())
        s1 = s0 + torch.stack(sh, dim=1)
        sv1 = sv31.clone()
        sv1[:, 30] = 1.0
        return s1, sv1
    s1, sv24 = m.update(e0, de, s0, sv31, dt, charlen, search=search)
    flag = torch.where(sv24[:, 23] >= 0.5, torch.zeros_like(sv24[:, 23]),
                       torch.ones_like(sv24[:, 23]))
    sv1 = torch.cat((sv24, e0 + de, flag[:, None], sv31[:, 31:]), dim=1)
    return s1, sv1
