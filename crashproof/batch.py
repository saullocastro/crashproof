r"""
=====================================================================
Batches of models (:mod:`crashproof.batch`)
=====================================================================

.. currentmodule:: crashproof.batch

Several models in one :class:`crashproof.solver.Model` of disjoint meshes, so
that one solver advances all of them with the same increment and one kernel
launch per phase.
"""
import numpy as np

from .solver import Model


def concat_models(models, own_materials=False):
    r"""One model of the disjoint meshes of several models

    Parameters
    ----------
    models : list of :class:`crashproof.solver.Model`
        Models with the same step time and amplitude time. Their materials
        are matched by name with those of the first model, whose material
        objects are used for all; materials of the same name must therefore
        have the same properties (not checked).
    own_materials : bool, optional
        Every model keeps its own material objects: the material list of the batch is the
        concatenation of the lists of the models, renamed ``'<k>:<name>'``, so the material
        constants may differ. The fused solver then needs 2 slots per coupon (MAXMAT of
        csrc/fex_core.h). Default False.

    Returns
    -------
    batch : :class:`crashproof.solver.Model`
        Nodes and elements of model ``k`` follow those of models ``0..k-1``.
        Extra attributes: ``n_models`` and ``offsets`` (n_models + 1,), the
        first element index of each model and the total number of elements.
        Node groups are renamed ``'<k>:<name>'``.

    Raises
    ------
    ValueError
        If the step or amplitude times differ, or a material name of a model
        is not among those of the first model.

    Notes
    -----
    The mass-scaling factors of each model are computed on its own (with
    :meth:`crashproof.solver.Model.mass_scale_factors`, or its override) and
    stored in ``ms_factor_override`` of the batch, so each mesh keeps its
    mass. The bulk viscosity, ``dt_factor`` and ``del_mode`` are those of the
    first model; ``del_inverted`` and ``jdel`` keep their defaults. The
    increment of a solver of the batch is the smallest of the models'
    stable increments: every model advances with it.
    """
    m0 = models[0]
    names = [mt.name for mt in m0.materials]
    mats, moff = (list(m0.materials) if not own_materials else []), 0
    nodes, conn, emat, orient, presc, pval, ms = [], [], [], [], [], [], []
    groups = {}
    off = 0
    for k, m in enumerate(models):
        if abs(m.T - m0.T) > 1e-15 or (m.T_amp or m.T) != (m0.T_amp or m0.T):
            raise ValueError('models in a batch need the same step and amplitude times')
        if own_materials:
            for mt in m.materials:
                mt.name = '%d:%s' % (k, mt.name)
            mats += list(m.materials)
            mapk = moff + np.arange(len(m.materials))
            moff += len(m.materials)
        else:
            mapk = np.array([names.index(mt.name) for mt in m.materials])
        nodes.append(m.nodes)
        conn.append(m.conn + off)
        emat.append(mapk[m.emat])
        orient.append(m.orient)
        presc.append(m.presc)
        pval.append(m.presc_val)
        ms.append(m.mass_scale_factors())
        for g, v in m.groups.items():
            groups['%d:%s' % (k, g)] = np.asarray(v) + off
        off += len(m.nodes)
    b = Model(np.concatenate(nodes), np.concatenate(conn), mats, np.concatenate(emat),
              np.concatenate(orient))
    b.presc = np.concatenate(presc)
    b.presc_val = np.concatenate(pval)
    b.groups = groups
    b.T, b.T_amp, b.bulk = m0.T, m0.T_amp, m0.bulk
    b.dt_factor, b.del_mode = m0.dt_factor, m0.del_mode
    b.ms_factor_override = np.concatenate(ms)
    b.n_models = len(models)
    b.offsets = np.cumsum([0] + [len(m.conn) for m in models])
    b.node_offsets = np.cumsum([0] + [len(m.nodes) for m in models])
    return b
