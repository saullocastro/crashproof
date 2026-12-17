import sys, json, numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, 'verif/crash')
from run_rad import read_csv, th_names
from crashproof.results import open_run
csvf, rd = sys.argv[1], sys.argv[2]
import csv
rows = list(csv.reader(open(csvf)))
head = rows[0]; data = [[float(x) for x in r] for r in rows[1:] if r]
r = open_run(rd)
names = th_names(head)
H = r.histories(*names)
n_val = n_bad = 0
for j, (n, h) in enumerate(zip(names, head)):
    col = H[n]
    assert len(col) == len(data), (len(col), len(data))
    for i in range(len(data)):
        a = float('%.10e' % col[i]); b = data[i][j]
        n_val += 1
        if not (a == b or (a != a and b != b)):
            n_bad += 1
            if n_bad < 5: print('diff', h, i, a, b)
q = r.quantities()
titles_ok = all(q[n]['title'] == h for n, h in zip(names, head))
print('columns %d rows %d values %d mismatches %d titles_ok %s' % (len(head), len(data), n_val, n_bad, titles_ok))
