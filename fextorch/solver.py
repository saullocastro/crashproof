r"""Explicit central-difference solver of C3D8 meshes (torch, fp64, CPU/CUDA).

Increment n -> n+1 (Abaqus/Explicit):
    v(n+1/2) = v(n-1/2) + (dt(n+1) + dt(n))/2 a(n)   (free dofs)
    v(n+1/2) = (ubar(t(n+1)) - u(n)) / dt(n+1)        (prescribed dofs)
    u(n+1) = u(n) + dt(n+1) v(n+1/2)
    a(n+1) = -fint(n+1) / m                           (free); abar (prescribed)
    reaction of a prescribed dof: fint + m abar.

Element (Abaqus C3D8): 2x2x2 Gauss points with the selectively reduced
(mean dilatation) volumetric part. Strain increment = sym(d du / d x_mid),
volumetric part replaced by the element mean, rotated to the corotational
material frame T of the point:
    'gn'      T = R(F(n+1)) Q  (Green-Naghdi; Q = material orientation)
    'jaumann' T(n+1) = dR T(n), dR = (I - W/2)^-1 (I + W/2), W = skew(d du/d x_mid)
Cauchy stress T s T^T (+ bulk-viscosity pressure) gives the internal forces in
the current configuration. Bulk viscosity as Abaqus: p = b1 rho c_d L_e edot_vol
plus -rho (b2 L_e edot_vol)^2 in compression (rho, c_d with the scaled mass).

State per point: stress s (ne, 8, 6) VUMAT order 11, 22, 33, 12, 23, 31 in the
material frame, SDVs per material group, frames for 'jaumann'.
"""
import math

import numpy as np
import torch

from . import hex8

VOIGT_W = (1., 1., 1., 2., 2., 2.)


def smooth_step(t, T):
    r"""Abaqus SMOOTH STEP from (0, 0) to (T, 1): value and second derivative"""
    s = t / T
    if s <= 0.:
        return 0., 0.
    if s >= 1.:
        return 1., 0.
    return s ** 3 * (10. - 15. * s + 6. * s * s), (60. * s - 180. * s * s + 120. * s ** 3) / T ** 2


def sym_to_voigt(A):
    return torch.stack([A[..., 0, 0], A[..., 1, 1], A[..., 2, 2],
                        A[..., 0, 1], A[..., 1, 2], A[..., 2, 0]], -1)


def voigt_to_sym(s):
    a, b, c, d, e, f = (s[..., k] for k in range(6))
    return torch.stack([torch.stack([a, d, f], -1),
                        torch.stack([d, b, e], -1),
                        torch.stack([f, e, c], -1)], -2)


def rot_to_frame(T, A):
    r"""T^T A T"""
    return T.transpose(-1, -2) @ A @ T


def rot_from_frame(T, A):
    r"""T A T^T"""
    return T @ A @ T.transpose(-1, -2)


class Model(object):
    r"""Mesh, materials, boundary conditions and step data (numpy, host side)

    nodes (nn, 3); conn (ne, 8) zero-based; materials: list; emat (ne,) index
    into materials; orient (ne, 3, 3) columns = local axes (identity if None);
    presc: (nn, 3) bool mask and presc_val (nn, 3) values at amplitude 1;
    groups: name -> node indices whose reactions are summed in the history;
    T: step time; amplitude T_amp (smooth step); bulk = (b1, b2);
    mass_scaling_dt: fixed mass scaling 'below min' target (None = off), with the
    element estimate of :meth:`abaqus_element_dt` (length key ``ms_length``).
    """
    def __init__(self, nodes, conn, materials, emat, orient=None):
        self.nodes = np.asarray(nodes, dtype=np.float64)
        self.conn = np.asarray(conn, dtype=np.int64)
        self.materials = list(materials)
        self.emat = np.asarray(emat, dtype=np.int64)
        ne = len(self.conn)
        self.orient = np.tile(np.eye(3), (ne, 1, 1)) if orient is None else np.asarray(orient, dtype=np.float64)
        nn = len(self.nodes)
        self.presc = np.zeros((nn, 3), dtype=bool)
        self.presc_val = np.zeros((nn, 3))
        self.groups = {}
        self.T = 1.0
        self.T_amp = None
        self.bulk = (0.06, 1.2)
        self.mass_scaling_dt = None
        self.ms_length = 'L_fb'
        self.dt_factor = 0.9
        # an element is also deleted when det J at any of its points falls to jdel * det J0 or below
        # (an inverted point for jdel = 0): the analysis would be invalid from there on
        self.del_inverted = True
        self.jdel = 0.0
        self.del_mode = 'any'   # Abaqus/Explicit C3D8 + VUMAT: element deleted when any point is deleted (D111)
        self.N, self.dN = hex8.shape_tables()
        self.geom = {k: v.numpy() for k, v in hex8.element_geometry(torch.as_tensor(self.nodes[self.conn]), self.dN).items()}

    def prescribe(self, nodes, dof, value):
        self.presc[nodes, dof] = True
        self.presc_val[nodes, dof] = value

    def abaqus_element_dt(self):
        r"""Element stable increments of the Abaqus element estimate,
        (sqrt(1 + b1^2) - b1) L / sqrt(M / rho), with M = mat.ms_modulus (the
        modulus Abaqus derives for the material) or mat.wave_modulus"""
        b1 = self.bulk[0]
        fac = math.sqrt(1 + b1 ** 2) - b1
        M = np.array([getattr(m, 'ms_modulus', getattr(m, 'wave_modulus', m.wave_modulus_max)) for m in self.materials])[self.emat]
        rho = np.array([m.rho for m in self.materials])[self.emat]
        # Abaqus applies 0.95 to VUMAT elements in the mass scaling (D110)
        f = np.array([getattr(m, 'ms_dt_factor', 1.0) for m in self.materials])[self.emat]
        return f * fac * self.geom[self.ms_length] / np.sqrt(M / rho)

    def mass_scale_factors(self):
        if getattr(self, 'ms_factor_override', None) is not None:
            return self.ms_factor_override
        dte = self.abaqus_element_dt()
        s = np.ones(len(self.conn))
        if self.mass_scaling_dt is not None:
            low = dte < self.mass_scaling_dt
            s[low] = (self.mass_scaling_dt / dte[low]) ** 2
        return s


class Solver(object):
    def __init__(self, model, device='cpu', dtype=torch.float64):
        m = model
        self.model = m
        self.dev = torch.device(device)
        self.dtype = dtype
        tt = lambda a, dt=dtype: torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device=self.dev)
        ne, nn = len(m.conn), len(m.nodes)
        self.ne, self.nn = ne, nn
        self.X0 = tt(m.nodes)
        self.conn = tt(m.conn, torch.int64)
        self.conn_flat = self.conn.reshape(-1)
        self.dN = tt(m.dN)
        self.Q = tt(m.orient)
        self.mats = m.materials
        rho = np.array([mt.rho for mt in m.materials])[m.emat]
        self.ms_factor = m.mass_scale_factors()
        rho_s = rho * self.ms_factor
        self.rho0 = tt(rho)
        self.rho_s = tt(rho_s)
        detJ0 = m.geom['detJ']
        self.detJ0 = tt(detJ0)
        me = np.einsum('ga,eg->ea', m.N, detJ0) * rho_s[:, None]      # row-sum lumped mass
        mass = np.zeros(nn)
        np.add.at(mass, m.conn.ravel(), me.ravel())
        mass_u = np.zeros(nn)
        np.add.at(mass_u, m.conn.ravel(), (np.einsum('ga,eg->ea', m.N, detJ0) * rho[:, None]).ravel())
        if np.any(mass <= 0):
            raise ValueError('nodes without mass')
        self.mass = tt(mass)
        self.mass_unscaled_total = mass_u.sum()
        self.mass_total = mass.sum()
        # wave modulus (bulk viscosity) and its bound (stable increment)
        Mw = np.array([getattr(mt, 'wave_modulus', mt.wave_modulus_max) for mt in m.materials])[m.emat]
        Mmax = np.array([mt.wave_modulus_max for mt in m.materials])[m.emat]
        self.cd = tt(np.sqrt(Mw / rho_s))
        self.cmax = tt(np.sqrt(Mmax / rho_s))
        # reference gradients for F
        dNdX0, _ = hex8.gradients(self.X0[self.conn], self.dN)
        self.dNdX0 = dNdX0
        # material groups
        self.groups = []
        nsdv_max = 0
        for k, mt in enumerate(m.materials):
            idx = np.nonzero(m.emat == k)[0]
            if len(idx) == 0:
                continue
            sv0 = np.zeros((len(idx), 8, mt.nsdv))
            if getattr(mt, 'sdv0', None) is not None:
                sv0[:] = mt.sdv0
            g = dict(mat=mt, idx=tt(idx, torch.int64), n=len(idx), sv=tt(sv0),
                     ener=torch.zeros(len(idx), 8, dtype=dtype, device=self.dev))
            if mt.frame == 'jaumann':
                g['Tj'] = self.Q[g['idx']][:, None].repeat(1, 8, 1, 1).contiguous()
            self.groups.append(g)
        # state
        z = lambda *s: torch.zeros(*s, dtype=dtype, device=self.dev)
        self.u, self.v, self.a, self.fint = z(nn, 3), z(nn, 3), z(nn, 3), z(nn, 3)
        self.stress = z(ne, 8, 6)
        self.le = z(ne, 8, 6)              # integrated corotational strain (tensor shear)
        self.ipact = torch.ones(ne, 8, dtype=torch.bool, device=self.dev)
        self.eact = torch.ones(ne, dtype=torch.bool, device=self.dev)
        self.presc = tt(m.presc, torch.bool)
        self.pval = tt(m.presc_val)
        self.rf = z(nn, 3)
        self.rgroups = {k: tt(np.asarray(v), torch.int64) for k, v in m.groups.items()}
        self.T = m.T
        self.T_amp = m.T if m.T_amp is None else m.T_amp
        self.b1, self.b2 = m.bulk
        self.t = 0.
        self.dt_prev = 0.
        self.inc = 0
        self.E = dict(ALLIE=z(()), ALLKE=z(()), ALLVD=z(()), ALLWK=z(()), ALLPD=z(()))
        self.dt = self.stable_dt()

    # ------------------------------------------------------------------
    def stable_dt(self, x=None):
        r"""Element bound of the stable increment on the current geometry:
        dt_factor (sqrt(1 + b1^2) - b1) min_e L_fb / c_max (one host sync)"""
        if x is None:
            x = self.X0 + self.u
        geo = hex8.element_geometry(x[self.conn], self.dN)
        fac = math.sqrt(1 + self.b1 ** 2) - self.b1
        dte = fac * geo['L_fb'] / self.cmax
        dte = torch.where(self.eact, dte, torch.full_like(dte, 1e30))
        return self.model.dt_factor * float(dte.min())

    # ------------------------------------------------------------------
    def step(self, dt=None):
        dt = self.dt if dt is None else dt
        if self.t + dt > self.T * (1 - 1e-12):
            dt = self.T - self.t
        t1 = self.t + dt
        amp, ampdd = smooth_step(t1, self.T_amp)
        dtavg = 0.5 * (dt + self.dt_prev)
        v = torch.where(self.presc, (amp * self.pval - self.u) / dt, self.v + dtavg * self.a)
        du = dt * v
        self.u = self.u + du
        self.v = v
        x = self.X0 + self.u
        xe = x[self.conn]
        dde = du[self.conn]
        xm = xe - 0.5 * dde
        dNe, detE = hex8.gradients(xe, self.dN)
        dNm, detM = hex8.gradients(xm, self.dN)
        VE = detE.sum(1)
        VM = detM.sum(1)
        G = torch.einsum('eai,egaj->egij', dde, dNm)                  # d du_i / d x_mid_j
        eps = 0.5 * (G + G.transpose(-1, -2))
        trg = eps.diagonal(dim1=-2, dim2=-1).sum(-1)                    # (ne, 8)
        trbar = (trg * detM).sum(1) / VM                                # (ne,)
        corr = (trbar[:, None] - trg) / 3.
        eye = torch.eye(3, dtype=self.dtype, device=self.dev)
        eps = eps + corr[..., None, None] * eye
        dNbE = torch.einsum('egai,eg->eai', dNe, detE) / VE[:, None, None]

        s_old = self.stress
        s_new = torch.empty_like(s_old)
        de_all = torch.empty_like(s_old)
        Tall = torch.empty(self.ne, 8, 3, 3, dtype=self.dtype, device=self.dev)
        Lc = VE.abs() ** (1. / 3.)                                       # VUMAT characteristic length
        for g in self.groups:
            idx = g['idx']
            mt = g['mat']
            if mt.frame == 'gn':
                F = torch.einsum('eai,egaj->egij', xe[idx], self.dNdX0[idx])
                R = hex8.polar_rotation(F)
                Tm = R @ self.Q[idx][:, None]
            else:
                Wsk = 0.5 * (G[idx] - G[idx].transpose(-1, -2))
                A, _ = hex8.inv3(eye - 0.5 * Wsk)
                Tm = A @ (eye + 0.5 * Wsk) @ g['Tj']
                g['Tj'] = Tm
            Tall[idx] = Tm
            em = sym_to_voigt(rot_to_frame(Tm, eps[idx]))               # tensor shear
            de_all[idx] = em
            n = g['n'] * 8
            s1, sv1, ener = mt.update(em.reshape(n, 6), s_old[idx].reshape(n, 6),
                                      g['sv'].reshape(n, -1), dt,
                                      Lc[idx][:, None].expand(-1, 8).reshape(n))
            s_new[idx] = s1.reshape(-1, 8, 6)
            g['sv'] = sv1.reshape(g['n'], 8, -1)
            g['ener'] = ener.reshape(g['n'], 8)
            if mt.delete_sdv is not None:
                alive = g['sv'][..., mt.delete_sdv] > 0.
                self.ipact[idx] = self.ipact[idx] & alive
        self.le = self.le + de_all
        if self.model.del_mode == 'all':
            self.eact = self.eact & self.ipact.any(1)
        else:
            self.eact = self.eact & self.ipact.all(1)
        if getattr(self.model, 'del_inverted', False):
            self.eact = self.eact & (detE > self.model.jdel * self.detJ0).all(1)
        live = self.ipact & self.eact[:, None]
        s_new = s_new * live[..., None]
        self.stress = s_new

        w = torch.as_tensor(VOIGT_W, dtype=self.dtype, device=self.dev)
        dW = ((0.5 * (s_old + s_new) * de_all * w).sum(-1) * detM).sum()
        # bulk viscosity on the current element length
        b = torch.einsum('egai,eg->eai', dNe, detE)
        Le = VE / torch.sqrt(2 * (b ** 2).sum((1, 2)))
        edot = trbar / dt
        pbv = self.b1 * self.rho_s * self.cd * Le * edot
        pbv = pbv - torch.where(edot < 0, self.rho_s * (self.b2 * Le * edot) ** 2, torch.zeros_like(edot))
        pbv = pbv * self.eact
        dVD = (pbv * trbar * VM).sum()

        sg = rot_from_frame(Tall, voigt_to_sym(s_new)) + (pbv[:, None, None, None] * eye)
        pm = sg.diagonal(dim1=-2, dim2=-1).sum(-1) / 3.                 # (ne, 8)
        fe = torch.einsum('egij,egaj->eai', sg * detE[..., None, None], dNe)
        fe = fe + torch.einsum('eg,egai->eai', pm * detE, dNbE[:, None] - dNe)
        fe = fe * self.eact[:, None, None]
        fint = torch.zeros_like(self.u).index_add_(0, self.conn_flat, fe.reshape(-1, 3))
        self.fint = fint
        a = torch.where(self.presc, ampdd * self.pval, -fint / self.mass[:, None])
        rf = torch.where(self.presc, fint + self.mass[:, None] * a, torch.zeros_like(fint))
        dWK = (0.5 * (rf + self.rf) * du).sum()
        self.rf = rf
        self.a = a
        E = self.E
        E['ALLIE'] = E['ALLIE'] + dW
        E['ALLVD'] = E['ALLVD'] + dVD
        E['ALLWK'] = E['ALLWK'] + dWK
        E['ALLKE'] = 0.5 * (self.mass[:, None] * v * v).sum()
        self.t = t1
        self.dt_prev = dt
        self.inc += 1

    # ------------------------------------------------------------------
    def allpd(self):
        s = 0.
        for g in self.groups:
            s = s + (g['ener'] * self.detJ0[g['idx']]).sum()
        return s

    def history(self):
        r"""Reactions per group (sum over nodes) and energies (host floats)"""
        out = dict(time=self.t, inc=self.inc, dt=self.dt_prev)
        for k, nodes in self.rgroups.items():
            out['RF_' + k] = self.rf[nodes].sum(0).cpu().numpy()
            out['U_' + k] = self.u[nodes].mean(0).cpu().numpy()
        for k, v in self.E.items():
            out[k] = float(v)
        out['ALLPD'] = float(self.allpd())
        out['ALLSE'] = out['ALLIE'] - out['ALLPD']
        return out
