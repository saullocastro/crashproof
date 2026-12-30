r"""
Compiled edge contact (:mod:`crashproof.explicit.fused_edge`)
=============================================================

:class:`FusedEdgeContact` is :class:`~crashproof.explicit.edge_contact.EdgeContact` with the narrow phase, the forces and the nodal sums
in a compiled extension (``csrc/fex_edge.h``, CPU with OpenMP or CUDA). The search, which runs once in many increments, and all lists are those of
the torch class, so both have the same pairs in the same order and agree to round-off. :func:`~crashproof.explicit.fused_contact.fuse_contacts`
switches the contacts of a model.
"""
import math

import torch

from ..ext_build import load_ext
from .edge_contact import NRES, NSTATE, R_W2, EdgeContact
from .rigid import contact_masses

__all__ = ['FusedEdgeContact']


class FusedEdgeContact(EdgeContact):
    r"""Compiled :class:`~crashproof.explicit.edge_contact.EdgeContact`, same parameters and attributes

    Notes
    -----
    Five loops without atomic operations: geometry of the pairs, the receiver of every ended pair, forces, the sum of every node over the
    sorted list of its pairs, the time step. The number of threads does not change the result. The device-time mode of the solver is not
    supported: the deletions and the search of this contact need numbers on the host.
    """

    def setup(self, solver):
        r"""Set-up of the torch class; needs ``torch.float64``

        Parameters
        ----------
        solver : CrashSolver
            The solver.
        """
        if solver.dtype != torch.float64:
            raise NotImplementedError('the compiled edge contact works in float64')
        super().setup(solver)

    def _set_pairs(self, p, i, j, state):
        super()._set_pairs(p, i, j, state)
        self.__dict__.pop('_lists', None)

    def restored(self, solver):
        r"""After a restart: the lists of the kernels are made again from the restored pairs

        Parameters
        ----------
        solver : CrashSolver
            The solver, after its state was restored.
        """
        self.__dict__.pop('_lists', None)

    def _classify(self, x):
        super()._classify(x)
        self.__dict__.pop('_lists', None)

    def _make_lists(self):
        p = self.passes[0]
        i, j = p.cand
        i32 = lambda t: t.to(torch.int32).contiguous()
        nd = torch.cat([p.sec[i], p.main[j]], 1).reshape(-1)
        order = torch.sort(nd, stable=True)[1]
        nptr = torch.zeros(self.nn + 1, dtype=torch.int32, device=self.dev)
        nptr[1:] = torch.cumsum(torch.bincount(nd, minlength=self.nn), 0)
        m, f64 = len(i), dict(dtype=torch.float64, device=self.dev)
        self._lists = ([i32(t) for t in (p.sec, p.round, p.level, p.seg, i, j, p.group, p.gptr, p.gpair, p.flip, p.gflip, p.count)] +
                       [nptr, i32(order), torch.zeros(m, dtype=torch.int32, device=self.dev)],
                       torch.zeros(m, 11, **f64), torch.zeros(self.nn, **f64), load_ext('edge_' + ('cuda' if self.dev.type == 'cuda' else 'cpu')))

    def _pair_forces(self, solver, dt):
        if '_lists' not in self.__dict__:
            self._make_lists()
        p = self.passes[0]
        ints, geo, sk, ext = self._lists
        m, f64 = len(p.cand[0]), dict(dtype=torch.float64, device=self.dev)
        new, o = torch.empty(m, NSTATE, **f64), torch.empty(m, NRES, **f64)
        self._F = torch.empty(self.nn, 3, **f64)
        c = lambda t: t.contiguous()
        ext.step([c(t) for t in (solver.X0, solver.u, solver.v, contact_masses(solver), p.gs, p.ks, p.length, p.state)] +
                 [new, o, geo, self._F, self.stifn, sk], ints, [self.fric, self.vis_s, self.stfac, *((0., 0.) if self.increment_penalty else self.stfac_mdt)], float(dt))
        return new, o

    def _sums(self, solver, new, o):
        w2 = float(o[:, R_W2].max())
        return self._F, 2. / math.sqrt(w2) if w2 > 0 else math.inf
