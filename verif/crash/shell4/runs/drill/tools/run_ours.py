import sys, json, os, time, torch
torch.set_num_threads(1)
sys.path.insert(0, os.path.expanduser('~/repos/crashproof/verif/crash/shell4'))
import drill_bench as b
out = sys.argv[1]
for spec in sys.argv[2:]:
    name, block, drl = spec.split(':')
    kw = dict(drilling=float(drl))
    t0 = time.time()
    r = b.run_ours(name, block=block, **kw)
    r.update(name=name, block=block, drilling=float(drl), wall=time.time() - t0)
    with open(out, 'a') as f:
        f.write(json.dumps(r) + '\n')
