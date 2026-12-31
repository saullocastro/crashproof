r"""Counters of the processor for the threads of this process (Linux, ``perf_event_open``): clock frequency and instructions per cycle

They separate what a timing cannot: a thread that takes longer because the clock is lower, because it waits for memory (fewer instructions per
cycle), or because it does more work (more instructions).
"""
import ctypes
import os
import struct

_libc = ctypes.CDLL(None, use_errno=True)
EVENTS = dict(cycles=(0, 0), instructions=(0, 1), misses=(0, 3), task_ns=(1, 1))       # type, number; misses: of the last-level cache


class Counters:
    r"""User-mode counters of the threads ``tids``; :meth:`read` gives {event: [value of each thread]} since the start"""

    def __init__(self, tids):
        self.f = {}
        for k, (typ, conf) in EVENTS.items():
            for t in tids:
                a = bytearray(112)
                struct.pack_into('IIQ', a, 0, typ, 112, conf)
                struct.pack_into('Q', a, 40, (1 << 5) | (1 << 6))              # without the kernel and the hypervisor
                fd = _libc.syscall(298, (ctypes.c_char * 112).from_buffer(a), t, -1, -1, 0)
                if fd < 0:
                    raise OSError(ctypes.get_errno(), 'perf_event_open: ' + k)
                self.f.setdefault(k, []).append(fd)

    def read(self):
        return {k: [struct.unpack('q', os.read(f, 8))[0] for f in q] for k, q in self.f.items()}


def summary(a, b):
    r"""Between two readings, over all threads: clock in GHz, instructions per cycle, instructions, GB/s of cache misses of 64 bytes for each thread"""
    d = {k: [y - x for x, y in zip(a[k], b[k])] for k in a}
    c, i, m, t = (sum(d[k]) for k in ('cycles', 'instructions', 'misses', 'task_ns'))
    return dict(ghz=c / max(t, 1), ipc=i / max(c, 1), instructions=i, miss_gb_s=64. * m / max(t, 1))
