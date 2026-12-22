# abaqus python extract_hist.py <job>.odb : all history outputs of the last step to <job>_hist.csv
import sys, os
from odbAccess import openOdb
odb = openOdb(sys.argv[1], readOnly=True)
base = os.path.splitext(sys.argv[1])[0]
st = odb.steps[odb.steps.keys()[-1]]
cols = []
for k, h in sorted(st.historyRegions.items()):
    for v, o in sorted(h.historyOutputs.items()):
        cols.append(('%s|%s' % (k, v), o.data))
n = min(len(c[1]) for c in cols)
f = open(base + '_hist.csv', 'w')
f.write('time,' + ','.join(c[0].replace(',', ';') for c in cols) + '\n')
for i in range(n):
    f.write('%.10e,' % cols[0][1][i][0] + ','.join('%.10e' % c[1][i][1] for c in cols) + '\n')
f.close()
odb.close()
