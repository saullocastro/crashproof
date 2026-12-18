r"""Abaqus python: history of the tube run (abaqus_tube.py) to <job>_hist.csv and the deleted
tube elements (STATUS = 0) per field frame to <job>_status.csv.

    abaqus python abq_extract.py tube.odb
"""
import sys
from odbAccess import openOdb

odb = openOdb(sys.argv[1], readOnly=True)
job = sys.argv[1][:-4]
st = odb.steps.values()[-1]
H = {}
for rn, reg in st.historyRegions.items():
    for k, v in reg.historyOutputs.items():
        name = k if rn.startswith('Assembly') else '%s@%s' % (k, rn.split('.')[-1])
        H[name] = v.data
keys = sorted(H)
t = [x[0] for x in H[keys[0]]]
# sum of the bottom reactions RF3 over the nodes
rf = [k for k in keys if k.startswith('RF3@')]
f = open(job + '_hist.csv', 'w')
cols = [k for k in keys if not k.startswith('RF3@')]
f.write('t,' + ','.join(cols) + ',RF3_bottom_sum\n')
for i in range(len(t)):
    vals = [H[k][i][1] if i < len(H[k]) else float('nan') for k in cols]
    s = 0.
    for k in rf:
        if '30627' in k:
            continue
        s += H[k][i][1]
    f.write('%.6g,' % t[i] + ','.join('%.8g' % x for x in vals) + ',%.8g\n' % s)
f.close()
g = open(job + '_status.csv', 'w')
g.write('t,deleted\n')
for fr in st.frames:
    if 'STATUS' not in fr.fieldOutputs.keys():
        continue
    v = fr.fieldOutputs['STATUS'].values
    seen = {}
    for x in v:
        seen[x.elementLabel] = min(seen.get(x.elementLabel, 1.), x.data)
    g.write('%.6g,%d\n' % (fr.frameValue, sum(1 for e in seen.values() if e < 0.5)))
g.close()
print('history keys', cols[:20], 'bottom RF nodes', len(rf))
