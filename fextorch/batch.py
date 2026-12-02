r"""Batching of several coupon models into one system of disjoint meshes.

All models must share the step time and amplitude; materials are matched by
name (the first model's material objects are used). Reference groups are
renamed ``<k>:<name>`` (k = position in the batch).
"""
import numpy as np

from .solver import Model


def concat_models(models):
    m0 = models[0]
    names = [mt.name for mt in m0.materials]
    nodes, conn, emat, orient, presc, pval, ms = [], [], [], [], [], [], []
    groups = {}
    off = 0
    for k, m in enumerate(models):
        if abs(m.T - m0.T) > 1e-15 or (m.T_amp or m.T) != (m0.T_amp or m0.T):
            raise ValueError('models in a batch need the same step and amplitude times')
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
    b = Model(np.concatenate(nodes), np.concatenate(conn), m0.materials, np.concatenate(emat),
              np.concatenate(orient))
    b.presc = np.concatenate(presc)
    b.presc_val = np.concatenate(pval)
    b.groups = groups
    b.T, b.T_amp, b.bulk = m0.T, m0.T_amp, m0.bulk
    b.dt_factor, b.del_mode = m0.dt_factor, m0.del_mode
    b.ms_factor_override = np.concatenate(ms)
    b.n_models = len(models)
    b.offsets = np.cumsum([0] + [len(m.conn) for m in models])
    return b
