# abaqus python extract_elements.py <job>.odb : per element of every frame -> <job>_elements.csv
# (frame, time, element, SDEG, STATUS, ELDMD, ELPD, EVOL, PEEQ) and centroids -> <job>_centroids.csv
import sys, os
from odbAccess import openOdb
odb = openOdb(sys.argv[1], readOnly=True)
base = os.path.splitext(sys.argv[1])[0]
st = odb.steps[odb.steps.keys()[-1]]
inst = odb.rootAssembly.instances.values()[0]
X = dict((n.label, n.coordinates) for n in inst.nodes)
g = open(base + '_centroids.csv', 'w')
g.write('element,x,y,z\n')
for e in inst.elements:
    c = [sum(X[n][k] for n in e.connectivity) / len(e.connectivity) for k in range(3)]
    g.write('%d,%.8e,%.8e,%.8e\n' % (e.label, c[0], c[1], c[2]))
g.close()
f = open(base + '_elements.csv', 'w')
V = ('SDEG', 'STATUS', 'ELDMD', 'ELPD', 'EVOL', 'PEEQ')
f.write('frame,time,element,' + ','.join(V) + '\n')
for i, fr in enumerate(st.frames):
    cols = []
    for v in V:
        d = {}
        if v in fr.fieldOutputs.keys():
            for x in fr.fieldOutputs[v].values:
                d[x.elementLabel] = x.data
        cols.append(d)
    for e in sorted(cols[0].keys()):
        f.write('%d,%.8e,%d,' % (i, fr.frameValue, e) + ','.join('%.8e' % c.get(e, float('nan')) for c in cols) + '\n')
f.close()
odb.close()
