r"""Prototype of the shell side of the layered-section interface (for the verification runs).

:class:`HookedShell4` is :class:`fextorch.explicit.shell4.Shell4` with the four changes listed
in :mod:`fextorch.explicit.composite` (points from the section, ``bind(R0)`` in ``setup``,
``charlen`` passed to ``update``, transverse shear through ``Gts``). Its ``_resultants`` is a
copy of the method of ``Shell4`` (December 2026) with these changes marked ``# hook``; the
library shells should get the same lines rather than this subclass.
"""
import inspect

import torch

from fextorch.explicit.plane_stress import shell_equivalent_strain_rate
from fextorch.explicit.shell4 import Shell4


class HookedShell4(Shell4):
    def __init__(self, conn, t, material, **kw):
        if hasattr(material, 'zeta'):
            kw['N'] = material.N                                            # hook 1
        super().__init__(conn, t, material, **kw)
        try:
            self._pass_charlen = 'charlen' in inspect.signature(material.update).parameters
        except (TypeError, ValueError):
            self._pass_charlen = False

    def setup(self, solver):
        super().setup(solver)
        m = self.material
        if hasattr(m, 'zeta'):                                               # hook 1
            for k in ('zeta', 'wN', 'wM'):
                setattr(self, k, torch.as_tensor(getattr(m, k), dtype=self.dtype, device=self.dev))
        if hasattr(m, 'bind'):                                               # hook 2
            m.bind(self.geometry(solver.X0[self.c])[0])

    def _resultants(self, de, dk, dg, A, dt):
        off_old = self.off
        off = torch.where(off_old < 0.1, torch.zeros_like(off_old),
                          torch.where(off_old < 1., 0.8 * off_old, off_old))
        self.active = self.active & (off > 0)
        act = self.active
        de = de * act[:, None]
        dk = dk * act[:, None]
        dg = dg * act[:, None]
        t = self.thk
        ne, N = self.ne, self.N
        zt = self.zeta[None, :] * t[:, None]
        deps = de[:, None, :] + zt[..., None] * dk[:, None, :]
        kw = {}
        if self._pass_epsd:
            epsd = shell_equivalent_strain_rate(de, dk, t, dt)
            kw['epsd'] = epsd[:, None].expand(ne, N).reshape(-1)
        if self._pass_charlen:                                               # hook 3
            kw['charlen'] = A.abs().sqrt()[:, None].expand(ne, N).reshape(-1)
        self._sv_old = self.sv
        out = self.material.update(deps.reshape(ne * N, 3), self.sig.reshape(ne * N, 3),
                                   self.sv.reshape(ne * N, -1), dt, **kw)
        sig = out[0].reshape(ne, N, 3)
        self.sv = out[1].reshape(ne, N, -1)
        if self.ithick:
            de33 = out[3].reshape(ne, N)
            self.thk = t + t * (self.wN[None, :] * de33).sum(1) * act
        self.edis = self.edis + t * A * (self.wN[None, :] * out[2].reshape(ne, N)).sum(1) * act
        self.sig = sig
        if hasattr(self.material, 'delete_flag'):
            failed = self.material.delete_flag(self.sv.reshape(ne * N, -1)).reshape(ne, N).any(1)
            off = torch.where(failed & (off == 1.) & act, torch.full_like(off, 0.8), off)
        self.off = off * act
        if hasattr(self.material, 'Gts'):                                    # hook 4
            self.tau = self.tau + self.kshear * torch.einsum('eij,ej->ei', self.material.Gts, dg)
        else:
            G = self.material.E / (2. * (1. + self.material.nu))
            self.tau = self.tau + self.kshear * G * dg
        Nn = t[:, None] * (self.wN[None, :, None] * sig).sum(1)
        Mn = (t * t)[:, None] * (self.wM[None, :, None] * sig).sum(1)
        Qn = t[:, None] * self.tau
        Nn = Nn + self._membrane_damping(de, t, A, dt)
        sc = self.off[:, None]
        Nn, Mn, Qn = Nn * sc, Mn * sc, Qn * sc
        self.eint = self.eint + A * (0.5 * (self.Nres + Nn) * de).sum(1) \
            + A * (0.5 * (self.Mres + Mn) * dk).sum(1) + A * (0.5 * (self.Qres + Qn) * dg).sum(1)
        self.Nres, self.Mres, self.Qres = Nn, Mn, Qn
        return de, dk, dg, Nn, Mn, Qn
