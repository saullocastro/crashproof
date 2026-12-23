r"""Where the time of a CUDA-graph increment goes (mixed model of ``time_mixed.py``), against the
device-time mode without graphs (diagnostic of gap #1, task 2 of cp_gpu_more3).

Prints, for each mode: ms per increment over ``--steps`` after ``--warm``, the graph captures in
the timed window and their host time, the bytes of the state slots that the graphs copy back per
increment (rebound slots), and the top CUDA kernels of a profiled window (torch.profiler).

    python verif/crash/fused/profile_graph.py [--scale 2] [--steps 100] [--warm 50] [--prof 20]
"""
import argparse
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
sys.path.insert(0, HERE)
import time_mixed  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402
from crashproof.explicit import step_graph  # noqa: E402


def run(scale, steps, warm, prof, graph):
    from crashproof.explicit.determinism import set_deterministic
    set_deterministic(True)
    torch.set_default_dtype(torch.float64)
    m = time_mixed._fuse(time_mixed.mixed_model(scale))
    s = CrashSolver(m, device='cuda', device_time=True, cuda_graph=graph)
    cap_t = []
    if graph:
        orig = step_graph.StepGraph._capture

        def timed(self, phase, pool):
            torch.cuda.synchronize()
            t0 = time.time()
            g = orig(self, phase, pool)
            torch.cuda.synchronize()
            cap_t.append((s.inc, phase, time.time() - t0))
            return g
        step_graph.StepGraph._capture = timed
    for _ in range(warm):
        s.step()
    torch.cuda.synchronize()
    ncap0 = len(cap_t)
    t0 = time.time()
    for _ in range(steps):
        s.step()
    torch.cuda.synchronize()
    dt = (time.time() - t0) / steps
    name = 'graphs' if graph else 'device time'
    print('== %s: %.3f ms/increment, ALLIE %.12e, inc %d' % (name, 1e3 * dt, float(s.E['ALLIE']), s.inc))
    if graph:
        g = s._graph
        print('   captures total %d, in timed window %d: %s' % (len(cap_t), len(cap_t) - ncap0,
              ['inc %d %s %.1f ms' % (i, p, 1e3 * x) for i, p, x in cap_t[ncap0:]][:20]))
        print('   all captures: %s' % ['inc %d %s %.1f ms' % (i, p, 1e3 * x) for i, p, x in cap_t][:30])
        sl = step_graph._slots(s)
        for ph, keys in g.changed.items():
            tot = 0
            big = []
            for key in keys:
                if key in sl:
                    t = sl[key][3]
                    nb = t.numel() * t.element_size()
                    tot += nb
                    big.append((nb, str(key[1]), type(sl[key][0]).__name__))
            big.sort(reverse=True)
            print('   phase %s: %d rebound slots, %.2f MB copied back per replay; largest %s'
                  % (ph, len(keys), tot / 1e6, ['%s.%s %.2f MB' % (o, k, b / 1e6) for b, k, o in big[:8]]))
    for c in m.contacts:
        print('   contact buf_gen %s, rebuilds %s' % (getattr(c, 'buf_gen', None), getattr(c, 'nrebuild', None)))
    if prof:
        from torch.profiler import profile, ProfilerActivity
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
            for _ in range(prof):
                s.step()
            torch.cuda.synchronize()
        print(p.key_averages().table(sort_by='cuda_time_total', row_limit=25, max_name_column_width=60))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scale', type=float, default=2.)
    ap.add_argument('--steps', type=int, default=100)
    ap.add_argument('--warm', type=int, default=50)
    ap.add_argument('--prof', type=int, default=20)
    ap.add_argument('--modes', nargs='*', default=['dev', 'graph'])
    a = ap.parse_args()
    for md in a.modes:
        run(a.scale, a.steps, a.warm, a.prof, md == 'graph')


if __name__ == '__main__':
    main()
