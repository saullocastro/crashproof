r"""Time per increment of models with loads, driven motions, pressure, walls and mass scaling: default mode, device-time mode, CUDA graphs.

A clamped plate of ``n`` x ``n`` compiled Belytschko-Tsay shells (J2 Johnson-Cook, 5 points) with the drives of
``check_devloads.py`` (``CASES``). Every run does ``--warm`` increments and then ``--repeat`` blocks of ``--steps``
timed increments; printed are the fastest and the median block. The displacements at the end of the modes are compared;
a run whose displacements are not finite is reported without times, and the script then ends with an error.

The cases ``hook/...`` (``HOOKS``, not in the default list) are the plate with nodal forces and in addition Rayleigh damping, kinetic
relaxation, a sphere with friction, a load switched by a sensor, or a stop criterion with limits of the energy error and the increment.

    ~/bin/pyfex verif/crash/fused/time_devloads.py [--device cpu|cuda] [--n 60 120] [--steps 100] [--warm 60] [--repeat 5] [case ...]

On CUDA the modes are ``default`` (the host waits for the time increment), ``device`` and ``graph``; on the CPU the first two.
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_devloads as cd  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402

CASES = ['none', 'force/table', 'velocity/smooth', 'displacement/smooth', 'mix/table', 'pressure/table', 'wall/friction', 'wall/moving', 'scaled/table']
HOOKS = ['hook/none', 'hook/damping', 'hook/relaxation', 'hook/sphere', 'hook/sensor', 'hook/limits']
MODES = {'default': dict(device_time=False), 'device': dict(device_time=True), 'graph': dict(device_time=True, cuda_graph=True)}


def hook(m, name, tip):
    r"""The plate with nodal forces and one of the hooks of ``check_devhooks.py``"""
    import check_devhooks as ch
    from crashproof.explicit.damping import add_damping
    from crashproof.explicit.sensors import SensorAmplitude, StopCriteria, VelocitySensor
    amp = lambda: cd.AMPS['table'](2e-4)
    if name == 'sensor':
        x = VelocitySensor(int(tip[-1]), 1., tdelay=2e-5)
        m.monitors.append(x)
        amp = lambda: SensorAmplitude(cd.AMPS['table'](2e-4), x)
    cd.drive(m, tip, cd.SIZE['bt'], 'force', amp, grow=1. / len(tip))
    m.v0 = m.X0[:, :1] / m.X0[:, 0].max() * np.array([[0., 0., -1e4]])
    if name in ('damping', 'relaxation'):
        add_damping(m, *ch.DAMPING['both' if name == 'damping' else 'kerel'](m, 2e-2))
    elif name == 'sphere':
        ch.wall(m, 'sphere-friction')
    elif name == 'limits':
        m.monitors.append(StopCriteria(emax=1e6, dt_min=1e-12))


def model(case, n):
    m, _, tip, _ = cd.structure('bt', n, n, T=1.)
    if case.startswith('hook/'):
        hook(m, case[5:], tip)
    elif case == 'none':
        m.v0 = m.X0[:, :1] / m.X0[:, 0].max() * np.array([[1e4, 0., 2e3]])
    else:
        how, amp = case.split('/')
        a = lambda: cd.AMPS[amp](2e-4)
        if how == 'pressure':
            # not cd.pressure: its pressure grows with the number of the segment, too much for a large plate
            m.loads.append(cd.Pressure(np.asarray(m.blocks[0].conn), 2., a()))
        elif how == 'wall':
            cd.wall(m, tip, cd.SIZE['bt'][0], amp)
        else:
            # up to twice the value of the first node: with more, the moment turns the corner node of a large plate by more
            # than 1 rad per increment and the run diverges in all modes
            cd.drive(m, tip, cd.SIZE['bt'], 'force' if how == 'scaled' else how, a, grow=1. / len(tip))
        if how == 'scaled':
            m.dt_min_target = 1.3 * float(CrashSolver(cd.structure('bt', n, n, T=1.)[0]).dt)
    assert cd.fuse_model(m) == 1
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cases', nargs='*')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--n', type=int, nargs='+', default=[60])
    ap.add_argument('--steps', type=int, default=100)
    ap.add_argument('--warm', type=int, default=60)
    ap.add_argument('--repeat', type=int, default=5)
    ap.add_argument('--modes', nargs='+', choices=sorted(MODES))
    a = ap.parse_args()
    sync = torch.cuda.synchronize if a.device.startswith('cuda') else lambda: None
    print('torch %s, %s, %d threads' % (torch.__version__, torch.cuda.get_device_name() if a.device != 'cpu' else 'cpu',
                                        torch.get_num_threads()))
    print('%-22s %7s %-8s %10s %10s %10s' % ('case', 'shells', 'mode', 'min ms', 'median ms', 'du'))
    bad = []
    for n in a.n:
        for c in a.cases or CASES:
            ref = None
            for mode in a.modes or (['default', 'device'] + (['graph'] if a.device != 'cpu' else [])):
                s = CrashSolver(model(c, n), device=a.device, **MODES[mode])
                for _ in range(a.warm):
                    s.step()
                ms = []
                for _ in range(a.repeat):
                    sync()
                    t0 = time.perf_counter()
                    for _ in range(a.steps):
                        s.step()
                    sync()
                    ms.append(1e3 * (time.perf_counter() - t0) / a.steps)
                if not bool(torch.isfinite(s.u).all()):
                    bad.append('%s, %d shells, %s' % (c, n * n, mode))
                    print(bad[-1] + ': the displacements are not finite, no times', flush=True)
                    continue
                ref = s.u.clone() if ref is None else ref
                print('%-22s %7d %-8s %10.3f %10.3f %10.1e' % (c, n * n, mode, min(ms), np.median(ms), float((s.u - ref).abs().max()
                      / ref.abs().max())), flush=True)
    if bad:
        sys.exit('not finite: ' + '; '.join(bad))


if __name__ == '__main__':
    main()
