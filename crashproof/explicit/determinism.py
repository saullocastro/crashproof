r"""
Reproducible sums on the GPU (:mod:`crashproof.explicit.determinism`)
=====================================================================

``Tensor.index_add_`` on a CUDA tensor adds the contributions with floating-point atomic
operations, in the order in which the threads reach memory. The rounding of each sum therefore
changes from one run to the next, and in a crash run (contact, damage, deletion) the last-bit
differences grow until two identical runs part visibly. The compiled shells, contact and rigid
bodies (:mod:`~crashproof.explicit.fused_shell`, :mod:`~crashproof.explicit.fused_contact`,
:mod:`~crashproof.explicit.fused_rigid`) and the nodal time step and pressure loads already
gather without atomics. This module switches the remaining scatter additions of the torch
paths (the internal forces of the torch element blocks, the nodal stiffness of the torch
contact) to the sorted segmented sum :func:`~crashproof.explicit.contact.segmented_sum` on CUDA
tensors. The nodal masses and inertias of the element blocks are always summed in this way, once at
the set-up of the solver, so that equal runs start from equal masses.

Off by default (environment variable ``FEX_DETERMINISTIC=1`` switches it on at import). On the
CPU nothing changes: ``index_add_`` adds the contributions one after the other in their order
and is reproducible as it is. Also covered: the cohesive contact, the tied interface and the
selective mass scaling. Cost per increment with the option on (A100 MIG 1g.10gb,
``verif/crash/layer_contact/det_cost.py``): torch Shell4 plates with a torch Type7 contact
+12 % (3,200 shells) and +5 % (9,800), with a cohesive contact +28 % and +36 % (a sort per
scatter, 12 scatters per increment in the interface); torch composite tube +1.4 %, compiled
tube 0 %. Hence off by default.

Notes
-----
:func:`index_add` with the option on equals ``index_add_`` up to the order of the additions of
each row: the contributions to a row are summed in the order in which they come (stable sort by
row), then added to the row. The sort and ``torch.bincount`` synchronise with the host, so the
option is meant for the set-up sums and the torch blocks, not for a CUDA graph.

References
----------
PyTorch documentation, Reproducibility (``torch.use_deterministic_algorithms``):
https://pytorch.org/docs/stable/notes/randomness.html
"""
import os

import torch

__all__ = ['set_deterministic', 'is_deterministic', 'index_add']

_ON = os.environ.get('FEX_DETERMINISTIC', '') not in ('', '0')


def set_deterministic(on=True):
    r"""Switch the reproducible scatter sums on or off (for the models set up afterwards)

    Parameters
    ----------
    on : bool, optional
        Default ``True``.

    Returns
    -------
    bool
        The previous setting.
    """
    global _ON
    prev = _ON
    _ON = bool(on)
    return prev


def is_deterministic():
    r"""``True`` when :func:`index_add` uses the sorted segmented sum on CUDA tensors"""
    return _ON


def index_add(out, idx, val):
    r"""``out.index_add_(0, idx, val)``, reproducible on CUDA when the option is on

    Parameters
    ----------
    out : (n, ...) tensor
        Target, modified in place.
    idx : (m,) int64 tensor
        Row of each contribution.
    val : (m, ...) tensor
        Contributions (trailing shape that of ``out``).

    Returns
    -------
    tensor
        ``out``.
    """
    # another type is a recorder of the sections, which calls this function again; no contributions: no contact pair in reach
    if _ON and out.is_cuda and isinstance(out, torch.Tensor) and len(idx):
        from .contact import segmented_sum
        n = out.shape[0]
        s = segmented_sum(idx, val.reshape(len(idx), -1), n)
        out += s.reshape(out.shape)
        return out
    return out.index_add_(0, idx, val)
