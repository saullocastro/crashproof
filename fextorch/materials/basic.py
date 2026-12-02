r"""Built-in materials of the explicit solver: isotropic and orthotropic
elasticity, isotropic elastic - perfectly plastic J2 (Abaqus ``*Elastic`` +
``*Plastic`` with one row).

Material interface (all tensors on the solver device, fp64):
    mat.nsdv                 number of state variables per point
    mat.rho                  density (unscaled)
    mat.frame                'gn' (Green-Naghdi, Abaqus VUMAT / orientation)
                             or 'jaumann' (Abaqus built-in, no orientation)
    mat.delete_sdv           0-based SDV index of the deletion flag (None if none)
    mat.wave_modulus_max     largest modulus for the stable increment bound
    mat.update(de, s0, sv, dt, charlen) -> (s1, sv1, ener)
        de, s0: (n, 6) strain increment (tensor shear) and stress, VUMAT order
        11, 22, 33, 12, 23, 31, in the corotational material frame;
        sv: (n, nsdv); charlen: (n,); ener: (n,) inelastic (dissipated)
        energy per unit reference volume, cumulative (ALLPD = sum ener V0).
"""
import numpy as np
import torch


def lame(E, nu):
    return E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))


class ElasticIso(object):
    def __init__(self, E, nu, rho, name=''):
        self.E, self.nu, self.rho, self.name = float(E), float(nu), float(rho), name
        self.lam, self.mu = lame(self.E, self.nu)
        self.nsdv = 0
        self.frame = 'jaumann'
        self.delete_sdv = None
        self.wave_modulus_max = self.lam + 2 * self.mu
        self.wave_modulus = self.lam + 2 * self.mu

    def update(self, de, s0, sv, dt, charlen):
        tr = de[:, :3].sum(1, keepdim=True)
        s1 = s0 + 2 * self.mu * de
        s1[:, :3] += self.lam * tr
        return s1, sv, torch.zeros_like(charlen)


class ElasticOrtho(object):
    r"""Linear elastic orthotropic in the material frame (engineering constants)"""
    def __init__(self, E1, E2, E3, nu12, nu13, nu23, G12, G13, G23, rho, name='',
                 frame='gn'):
        S = np.zeros((6, 6))
        S[0, 0], S[1, 1], S[2, 2] = 1 / E1, 1 / E2, 1 / E3
        S[0, 1] = S[1, 0] = -nu12 / E1
        S[0, 2] = S[2, 0] = -nu13 / E1
        S[1, 2] = S[2, 1] = -nu23 / E2
        # VUMAT order 12, 23, 31 with engineering shear in S
        S[3, 3], S[4, 4], S[5, 5] = 1 / G12, 1 / G23, 1 / G13
        C = np.linalg.inv(S)
        self.C_np = C
        self.Ct = None
        self.rho, self.name, self.frame = float(rho), name, frame
        self.nsdv = 0
        self.delete_sdv = None
        self.wave_modulus_max = float(max(C[0, 0], C[1, 1], C[2, 2]))

    def update(self, de, s0, sv, dt, charlen):
        if self.Ct is None or self.Ct.device != de.device:
            self.Ct = torch.as_tensor(self.C_np, dtype=de.dtype, device=de.device)
        ee = de.clone()
        ee[:, 3:] *= 2.0                       # tensor -> engineering shear
        return s0 + ee @ self.Ct.T, sv, torch.zeros_like(charlen)


class J2PerfectPlastic(object):
    r"""Isotropic elasticity, von Mises yield at ``sy``, no hardening (radial
    return). SDV: 0 PEEQ, 1 dissipated energy per unit volume."""
    def __init__(self, E, nu, sy, rho, name=''):
        self.E, self.nu, self.sy, self.rho, self.name = float(E), float(nu), float(sy), float(rho), name
        self.lam, self.mu = lame(self.E, self.nu)
        self.nsdv = 2
        self.frame = 'jaumann'
        self.delete_sdv = None
        self.wave_modulus_max = self.lam + 2 * self.mu
        self.wave_modulus = self.lam + 2 * self.mu

    def update(self, de, s0, sv, dt, charlen):
        tr = de[:, :3].sum(1, keepdim=True)
        st = s0 + 2 * self.mu * de
        st[:, :3] += self.lam * tr
        p = st[:, :3].mean(1, keepdim=True)
        s = st.clone()
        s[:, :3] -= p
        q = torch.sqrt(1.5 * ((s[:, :3] ** 2).sum(1) + 2 * (s[:, 3:] ** 2).sum(1)))
        over = q > self.sy
        fac = torch.where(over, self.sy / torch.clamp(q, min=1e-300), torch.ones_like(q))
        s1 = s * fac[:, None]
        s1[:, :3] += p
        dep = torch.where(over, (q - self.sy) / (3 * self.mu), torch.zeros_like(q))
        sv1 = sv.clone()
        sv1[:, 0] = sv[:, 0] + dep
        sv1[:, 1] = sv[:, 1] + self.sy * dep
        return s1, sv1, sv1[:, 1]
