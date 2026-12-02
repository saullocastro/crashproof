r"""ccf3d (VUMAT ccf3d_vumat.f) as a solver material: conversion between the solver's
VUMAT order (11, 22, 33, 12, 23, 31, tensor shear) and ccfcore order (11, 22, 33, 12, 13,
23, engineering shear), 31 SDVs (25-30 total strain, 31 deletion flag), GN frame.

Mass scaling as Abaqus (D110): element estimate with the modulus Abaqus derives for this
VUMAT (12,026.115 MPa for the coupon props, from the EDT of the box elements) and the
factor 0.95 Abaqus applies to VUMAT elements. Stable increment bound: largest eigenvalue
of the undamaged stiffness in Mandel form.
"""
import numpy as np
import torch

from .ccf3d import vumat_ccf3d

# ccfcore index i -> solver (VUMAT) index
MAP = [0, 1, 2, 3, 5, 4]
FAC = torch.tensor([1., 1., 1., 2., 2., 2.], dtype=torch.float64)


def ortho_C(E1, E2, E3, nu12, nu13, nu23, G12, G13, G23):
    S = np.zeros((6, 6))
    S[0, 0], S[1, 1], S[2, 2] = 1 / E1, 1 / E2, 1 / E3
    S[0, 1] = S[1, 0] = -nu12 / E1
    S[0, 2] = S[2, 0] = -nu13 / E1
    S[1, 2] = S[2, 1] = -nu23 / E2
    S[3, 3], S[4, 4], S[5, 5] = 1 / G12, 1 / G13, 1 / G23
    return np.linalg.inv(S)


class CCF3D(object):
    def __init__(self, md, ms_modulus=12026.115, search='compact'):
        self.name = md['name']
        self.props = [float(v) for v in md['user']]
        self.rho = float(md['density'])
        self.nsdv = int(md.get('depvar', 31))
        if self.nsdv < 31:
            self.nsdv = 31
        self.delete_sdv = (int(md['delete']) - 1) if md.get('delete') else None
        self.frame = 'gn'
        self.search = search
        self.ms_modulus = float(ms_modulus)
        self.ms_dt_factor = 0.95
        self.wave_modulus = self.ms_modulus
        C = ortho_C(*self.props[:9])
        W = np.diag([1, 1, 1, np.sqrt(2), np.sqrt(2), np.sqrt(2)])
        self.wave_modulus_max = float(np.linalg.eigvalsh(W @ C @ W).max())
        self.sdv0 = np.zeros(self.nsdv)
        self.sdv0[30] = 1.0           # set by the packaging call in Abaqus
        self._fac = None

    def update(self, de, s0, sv, dt, charlen):
        if self._fac is None or self._fac.device != de.device:
            self._fac = FAC.to(de.device)
        dec = de[:, MAP] * self._fac
        s0c = s0[:, MAP]
        s1c, sv1 = vumat_ccf3d(self.props, None, dec, s0c, sv, dt, charlen, search=self.search)
        s1 = torch.empty_like(s1c)
        s1[:, MAP] = s1c
        return s1, sv1, sv1[:, 18]
