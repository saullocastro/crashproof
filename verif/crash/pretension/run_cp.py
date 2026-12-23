r"""crashproof runs of the bolted lap joint (see make_decks.py)

    python run_cp.py preload  OUTDIR   # explicit preload (load control, damped), lock, pull
    python run_cp.py handover OUTDIR STATE.npz   # start from the Abaqus/Standard state, pull
    python run_cp.py handover_v2 OUTDIR STATE.npz   # the same with its contact forces (v2)
    python run_cp.py handover_t25_v1 OUTDIR STATE.npz   # the contact pairs as Type25, v1 state
    python run_cp.py handover_t25_v2 OUTDIR STATE.npz   # the same with the contact forces (v2)
    python run_cp.py handover_t25_one OUTDIR STATE.npz  # v2 forces, Type25(one_sided=True)
    python run_cp.py handover_settle OUTDIR STATE.npz   # v1 state, 1 ms settle step, pull
    python run_cp.py roundtrip OUTDIR  # crashproof preload -> state file -> restart at rest

The model is read from lap_xpl.inp by model_from_abaqus (B31 is not read by the reader: the
bolt is added here as a Beam block with the elements 4001-4004 of the deck); the pretension is a
PretensionSection on element 4002 (section at node 4003, normal +z), as *PRE-TENSION SECTION,
ELEMENT=4002 of lap_std.inp. Output: an agent run folder (history.h5 with the preload force) and
a CSV of time, pull displacement, pull force, bolt force, adjustment, energies.
"""
import math
import os
import sys

import numpy as np
import torch

from crashproof.explicit.from_abaqus import model_from_abaqus
from crashproof.explicit.beam import Beam
from crashproof.explicit.contact import Type25
from crashproof.explicit.solver import CrashSolver
from crashproof.explicit.pretension import ElementCut, PretensionSection, add_pretension
from crashproof.explicit.damping import RayleighDamping, add_damping
from crashproof.explicit.agent_output import AgentOutput, node_probe
from crashproof.explicit import handover as ho

HERE = os.path.dirname(os.path.abspath(__file__))
P = 10000.
T_RAMP, T_LOCK = 1.0e-3, 2.0e-3
T_PULL = 4e-3
ALPHA = 1.5e4


class Delayed:
    r"""Amplitude ``a(t - t0)`` (zero before ``t0``)"""

    def __init__(self, amp, t0):
        self.amp, self.t0 = amp, t0

    def __call__(self, t):
        return self.amp(t - self.t0) if t >= self.t0 else 0.


def build(t0_pull):
    import warnings
    warnings.simplefilter('ignore')
    m = model_from_abaqus(os.path.join(HERE, 'lap_xpl.inp'), strict=False)
    inp = m.abaqus.input
    bn = [inp.node_index[('', k)] for k in range(4001, 4006)]
    bn = np.asarray(bn, np.int64)
    rot = np.zeros(len(m.X0), bool) if m.rot is None else np.asarray(m.rot, bool).copy()
    rot[bn] = True
    m.rot = rot
    r = 4.
    A, I = math.pi * r * r, math.pi * r ** 4 / 4
    blk = Beam(np.c_[bn[:-1], bn[1:]], A, I, I, 2 * I, 210000., 0.3, 7.85e-9,
               yaxis=np.tile([1., 0., 0.], (4, 1)))
    blk.elem_id = np.arange(4001, 4005)
    m.blocks.append(blk)
    for p in m.prescribed:
        if p.kind == 'displacement':
            p.amplitude = Delayed(p.amplitude, t0_pull)
            pull = np.asarray(p.nodes)
    m.T = t0_pull + T_PULL
    return m, blk, pull


def to_type25(m, **kw):
    r"""The Type7 contact pairs of the model as Type25 (same surfaces, stiffness and friction);
    ``kw``: further options of Type25"""
    for i, c in enumerate(m.contacts):
        c.sec_surf.name, c.main_surf.name = c.name.split('/')
        m.contacts[i] = Type25(c.sec_surf, c.main_surf, fric=c.fric, **kw)
        m.contacts[i].name = c.name


def resultants(c):
    r"""Normal (z) and tangential (x) force of a contact pair on its first surface. ``fn_sum`` of
    Type25 adds its two passes, whose forces have opposite signs: its nodal forces are summed over
    the nodes of the first surface instead"""
    if c.fn_sum is None:
        return 0., 0.
    if isinstance(c, Type25):
        f = c.f_prev[c.passes[0].sec].sum(0)
        return f[2], f[0]
    return c.fn_sum[2], c.ft_sum[0]


def probes(pull, sec):
    return [node_probe('pull_u', pull, 'U', comp=0),
            node_probe('pull_rf', pull, 'RF', comp=0, reduce='sum')]


def run(m, blk, pull, sec, out, tag):
    s = CrashSolver(m)
    ao = AgentOutput(s, os.path.join(out, tag), hist_dt=m.T / 400, probes=probes(pull, sec),
                     fields_at_end=False, overwrite=True, node_fields=())
    rows = []
    pidx = torch.as_tensor(pull)

    def rec(s):
        rows.append((s.t, float(s.u[pidx, 0].mean()), float(s.rf[pidx, 0].sum()), float(sec.T[0]),
                     float(sec.delta[0]), s.E['ALLKE'], s.E['ALLIE'], s.E['ALLWK'], s.E['ALLCT'],
                     float(blk.F[1, 0]))
                    + tuple(float(v) for c in s.model.contacts for v in resultants(c)))
    rec(s)
    every = max(1, int(m.T / 400 / s.dt))
    ao.start() if hasattr(ao, 'start') else None
    while s.t < m.T * (1 - 1e-12):
        s.step()
        if s.inc % every == 0:
            rec(s)
            ao.record_history()
    rec(s)
    ao.close() if hasattr(ao, 'close') else None
    np.savetxt(os.path.join(out, tag + '.csv'), np.array(rows), delimiter=',',
               header='t,u_pull,rf_pull,bolt_T,delta,ALLKE,ALLIE,ALLWK,ALLCT,bolt_F_el2,'
               + ','.join('fz_%s,fx_%s' % (c.name, c.name) for c in m.contacts))
    return s


def preload(out):
    m, blk, pull = build(T_LOCK)
    sec = PretensionSection(ElementCut(blk, 1), force=P, t_ramp=T_RAMP, t_lock=T_LOCK,
                            damping_ratio=1., name='bolt')
    add_pretension(m, sec)
    add_damping(m, RayleighDamping(alpha=ALPHA, tstop=T_LOCK))
    return run(m, blk, pull, sec, out, 'preload'), sec


def handover(out, state_path, tag='handover', contact=False, type25=False, one_sided=False,
             hg_visc_energy='end'):
    r"""Start from the state file and pull at once; ``contact``: use its contact data (format
    version 2: the contacts start with the normal forces of the file), else as version 1"""
    st = (ho.state_from_abaqus_npz(state_path) if state_path.endswith('.npz')
          else ho.read_state(state_path))
    m, blk, pull = build(0.)
    if type25:
        to_type25(m, one_sided=one_sided)
    for b in m.blocks:
        if hasattr(b, 'hg_visc_energy'):
            b.hg_visc_energy = hg_visc_energy
    hook = ho.apply_state(m, st, missing='skip', contact=contact)   # the pre-tension node 9999
    d0 = st.pretension['bolt']['delta']
    sec = PretensionSection(ElementCut(blk, 1), mode='locked', delta0=d0, name='bolt')
    add_pretension(m, sec)
    s = run(m, blk, pull, sec, out, tag)
    rep = dict(hook.report)
    for r in rep.pop('contact', []):
        print(tag, 'contact', r)
    print(tag, 'elements set', rep, 'delta0', d0)
    return s, sec


def handover_settle(out, state_path, t_settle=1e-3):
    r"""Hand-over, then the file's preload held by load control (damped) for ``t_settle`` while
    the penalty contacts take up the clamping (the file has no contact pressure), lock, pull"""
    st = (ho.state_from_abaqus_npz(state_path) if state_path.endswith('.npz')
          else ho.read_state(state_path))
    m, blk, pull = build(t_settle)
    ho.apply_state(m, st, missing='skip', contact=False)
    d0 = st.pretension['bolt']['delta']
    F0 = float(np.asarray(st.pretension['bolt']['force']).ravel()[0])
    sec = PretensionSection(ElementCut(blk, 1), force=F0, t_ramp=0., t_lock=t_settle, delta0=d0,
                            damping_ratio=1., name='bolt')
    add_pretension(m, sec)
    add_damping(m, RayleighDamping(alpha=ALPHA, tstop=t_settle))
    s = run(m, blk, pull, sec, out, 'handover_settle')
    print('handover_settle: delta at lock %.5e' % float(sec.delta[0]))
    return s, sec


def roundtrip(out):
    s, sec = preload_only(out)
    st = ho.state_from_solver(s)
    path = os.path.join(out, 'cp_state.h5')
    ho.write_state(path, st)
    # restart from the state with no pull: stays at rest?
    st = ho.read_state(path)
    for tag, v2 in (('rest', True), ('rest_v1', False)):
        m, blk, pull = build(1e9)
        m.T = 1e-3
        hook = ho.apply_state(m, st, contact=v2)
        sec2 = PretensionSection(ElementCut(blk, 1), mode='locked',
                                 delta0=st.pretension['bolt']['delta'], name='bolt')
        add_pretension(m, sec2)
        s2 = run(m, blk, pull, sec2, out, tag)
        for r in hook.report.get('contact', []):
            print(tag, 'contact', r)
        print('roundtrip %s: KE end %.3e, IE %.4e, T0 %.2f T end %.2f' % (
            tag, s2.E['ALLKE'], s2.E['ALLIE'], float(st.pretension['bolt']['force'][0]),
            float(sec2.T[0])))
    return s2


def preload_only(out):
    m, blk, pull = build(1e9)
    m.T = T_LOCK + 1e-3
    sec = PretensionSection(ElementCut(blk, 1), force=P, t_ramp=T_RAMP, t_lock=T_LOCK,
                            damping_ratio=1., name='bolt')
    add_pretension(m, sec)
    add_damping(m, RayleighDamping(alpha=ALPHA))
    return run(m, blk, pull, sec, out, 'preload_only'), sec


if __name__ == '__main__':
    mode, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4')))
    if mode == 'preload':
        s, sec = preload(out)
        print('preload: T at lock %.2f, delta %.5e, final T %.2f' % (sec.T[0], sec.delta[0], sec.T[0]))
    elif mode == 'handover':
        handover(out, sys.argv[3])
    elif mode == 'handover_v2':
        handover(out, sys.argv[3], tag=sys.argv[4] if len(sys.argv) > 4 else 'handover_v2',
                 contact=True)
    elif mode in ('handover_t25_v1', 'handover_t25_v2'):
        handover(out, sys.argv[3], tag=mode, contact=mode.endswith('v2'), type25=True)
    elif mode == 'handover_t25_one':
        handover(out, sys.argv[3], tag=mode, contact=True, type25=True, one_sided=True)
    elif mode == 'handover_settle':
        handover_settle(out, sys.argv[3])
    elif mode == 'roundtrip':
        roundtrip(out)
